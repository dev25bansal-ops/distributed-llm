"""Run three minutes of real mixed inference per mode and sample owned trees.

Accepts scripts/verify_launch.py options and always enables its reliability
checks. The defaults exercise TinyStories with four clients for 180 seconds
in each mode. This is a bounded CPU probe, not production capacity evidence.
"""
import concurrent.futures
import itertools
import json
import math
import statistics
import sys
import threading
import time
import urllib.error

import psutil
import verify_launch

DURATION = 180
CLIENTS = 4
MAX_GROWTH_PER_OWNED_TREE = 256 * 1024 * 1024


class ProfileVerification(verify_launch.Verification):
    def check_reliability(self, payload, expected):
        super().check_reliability(payload, expected)
        processes = [psutil.Process(proc.pid) for proc in self.processes]

        def snapshot():
            groups = []
            for parent in processes:
                owned = [parent, *parent.children(recursive=True)]
                groups.append({
                    'processes': len(owned),
                    'rss_bytes': sum(proc.memory_info().rss for proc in owned),
                    'threads': sum(proc.num_threads() for proc in owned),
                    'handles': sum(proc.num_handles() if sys.platform == 'win32' else proc.num_fds() for proc in owned),
                })
            return groups

        initial = snapshot()
        samples = []
        stop = threading.Event()
        sampling_errors = []

        def sample():
            while not stop.is_set():
                try:
                    samples.append({'seconds': round(time.monotonic() - started, 3), 'processes': snapshot()})
                except Exception as error:
                    sampling_errors.append(type(error).__name__)
                    return
                stop.wait(1)

        started = time.monotonic()
        deadline = started + DURATION
        numbers = itertools.count(10000)

        def client():
            outcomes = []
            while time.monotonic() < deadline:
                index = next(numbers)
                body = {**payload, 'seed': index, 'stream': bool(index % 2)}
                request_started = time.monotonic()
                try:
                    with self.request('/v1/chat/completions', body) as response:
                        if not body['stream']:
                            answer = json.load(response)
                            text, response_id = answer['choices'][0]['message']['content'], answer['id']
                        else:
                            text, response_id, done = '', None, False
                            for raw in response:
                                if not raw.startswith(b'data: '):
                                    continue
                                if raw.strip() == b'data: [DONE]':
                                    done = True
                                    break
                                chunk = json.loads(raw[6:])
                                if 'error' in chunk:
                                    raise AssertionError('SSE error during sustained probe')
                                response_id = chunk['id']
                                text += chunk['choices'][0]['delta'].get('content', '')
                            assert done, 'SSE ended without DONE'
                    assert text == expected, 'Greedy output changed under load'
                    outcomes.append({'status': 200, 'stream': body['stream'], 'id': response_id,
                                     'seconds': round(time.monotonic() - request_started, 4)})
                except urllib.error.HTTPError as error:
                    with error:
                        if error.code != 429:
                            raise AssertionError(f'Unexpected HTTP {error.code} under load') from error
                        retry = error.headers.get('Retry-After', '1')
                    try:
                        pause = min(5, max(0.25, float(retry)))
                    except ValueError:
                        pause = 1
                    outcomes.append({'status': 429, 'stream': body['stream'], 'seconds': round(time.monotonic() - request_started, 4)})
                    time.sleep(pause)
            return outcomes

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=CLIENTS) as pool:
                outcomes = [outcome for client_outcomes in pool.map(lambda _: client(), range(CLIENTS))
                            for outcome in client_outcomes]
        finally:
            stop.set()
            sampler.join(5)

        elapsed = time.monotonic() - started
        final = snapshot()
        accepted = [outcome for outcome in outcomes if outcome['status'] == 200]
        latencies = sorted(outcome['seconds'] for outcome in accepted)
        sampled_peak = [max(sample['processes'][i]['rss_bytes'] for sample in samples) for i in range(len(processes))]
        report = {
            'configured_seconds': DURATION, 'elapsed_seconds': round(elapsed, 3),
            'client_workers': CLIENTS, 'requests': len(outcomes), 'accepted': len(accepted),
            'resource_scope': 'Each owned launcher plus all descendants; RSS sums can count shared pages more than once',
            'rate_limited': len(outcomes) - len(accepted), 'max_rss_growth_per_owned_tree_bytes': MAX_GROWTH_PER_OWNED_TREE,
            'model': self.args.model, 'device': self.args.device, 'dtype': 'float32',
            'prompt': self.args.prompt, 'max_tokens': self.args.max_tokens,
            'sample_interval_seconds': 1, 'initial': initial, 'sampled_peak_rss_bytes': sampled_peak,
            'final': final, 'sampling_errors': sampling_errors,
            'latency_seconds': {'median': statistics.median(latencies), 'p95': latencies[math.ceil(len(latencies) * 0.95) - 1], 'max': max(latencies)},
            'accepted_per_second': round(len(accepted) / elapsed, 3),
            'outcomes': outcomes, 'samples': samples,
            'limits': ['One model, fixed prompt, float32, four clients on one computer',
                       'One-second sampled RSS misses transient allocation peaks',
                       'Three-minute probe does not establish long-term leak absence or production capacity'],
        }
        self.result['extended_load'] = report
        (self.directory / 'extended-load.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
        self.check('extended load completes requests for at least three minutes', elapsed >= DURATION and len(accepted) >= 24)
        self.check('extended load response IDs are distinct', len({outcome['id'] for outcome in accepted}) == len(accepted))
        self.check('extended load includes JSON and SSE completions', {outcome['stream'] for outcome in accepted} == {False, True})
        self.check('owned processes remain available to the resource sampler', not sampling_errors and not sampler.is_alive())
        self.check('sampled owned-process-tree RSS growth stays within the declared 256 MiB envelope',
                   all(peak - before['rss_bytes'] <= MAX_GROWTH_PER_OWNED_TREE for peak, before in zip(sampled_peak, initial)))
        self.check('ready after extended load', self.status('/ready') == 200)
        with self.request('/v1/chat/completions', {**payload, 'seed': next(numbers), 'stream': False}) as response:
            self.check('fresh inference after extended load matches baseline',
                       json.load(response)['choices'][0]['message']['content'] == expected)
        print(f'[{self.mode}] {len(accepted)} accepted; {report["rate_limited"]} rate limited over {elapsed:.1f}s', flush=True)


if __name__ == '__main__':
    verify_launch.Verification = ProfileVerification
    if '--reliability' not in sys.argv:
        sys.argv.append('--reliability')
    raise SystemExit(verify_launch.main())
