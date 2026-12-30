"""Run the bounded load verifier while sampling owned servers from startup.

Accepts verify_launch.py arguments and enables the three-minute, four-client
probe in each selected mode. Samples coordinator/worker RSS every 0.2 seconds
from startup through restart and shutdown. The client/verifier is excluded.
Shared pages may be counted repeatedly; sampled sums can miss brief peaks.
This does not establish a production memory bound or saturation capacity.
"""
from __future__ import annotations

import json
import threading
import time

import psutil
import verify_launch
import verify_launch_load


class MeasuredVerification(verify_launch_load.ProfileVerification):
    def spawn(self, label, *args, **kwargs):
        proc = super().spawn(label, *args, **kwargs)
        self.labels[proc.pid] = label
        return proc

    def run(self):
        self.labels = {}
        samples, observed, errors = [], {}, []
        stop = threading.Event()
        started = time.monotonic()

        def sample():
            while not stop.is_set():
                owned = {}
                for child in tuple(self.processes):
                    try:
                        parent = psutil.Process(child.pid)
                        for proc in (parent, *parent.children(recursive=True)):
                            owned[proc.pid] = proc
                    except psutil.NoSuchProcess:
                        continue
                    except Exception as exc:
                        errors.append(type(exc).__name__)
                total = 0
                values = []
                for pid, proc in owned.items():
                    try:
                        memory = proc.memory_info()
                        total += memory.rss
                        item = observed.setdefault(pid, {'pid': pid, 'label': self.labels.get(pid, 'owned descendant'), 'max_sampled_rss_bytes': 0, 'highest_observed_os_peak_rss_bytes': 0})
                        item['max_sampled_rss_bytes'] = max(item['max_sampled_rss_bytes'], memory.rss)
                        item['highest_observed_os_peak_rss_bytes'] = max(item['highest_observed_os_peak_rss_bytes'], getattr(memory, 'peak_wset', 0))
                        values.append({'pid': pid, 'rss_bytes': memory.rss})
                    except psutil.NoSuchProcess:
                        continue
                    except Exception as exc:
                        errors.append(type(exc).__name__)
                samples.append({'seconds': round(time.monotonic() - started, 3), 'rss_sum_bytes': total, 'processes': values})
                stop.wait(0.2)

        thread = threading.Thread(target=sample, daemon=True)
        thread.start()
        try:
            result = super().run()
        finally:
            stop.set()
            thread.join(5)
        resource = {
            'scope': 'Coordinator and worker processes launched by the verifier, plus their descendants; verifier parent excluded',
            'nominal_sample_interval_seconds': 0.2,
            'sampled_peak_rss_sum_bytes': max(x['rss_sum_bytes'] for x in samples),
            'sampled_processes': list(observed.values()),
            'sampling_errors': errors, 'sampler_stopped': not thread.is_alive(),
            'all_observed_pids_exited': all(not psutil.pid_exists(pid) for pid in observed),
            'samples': samples,
            'limitations': ['RSS sums count shared pages in multiple processes', 'Sampling can miss brief simultaneous peaks', 'Observed OS process peaks occur at different times and must not be summed as a simultaneous peak', 'One computer and one run; no production memory bound, saturation limit or independent-machine claim'],
        }
        if errors or thread.is_alive() or not resource['all_observed_pids_exited']:
            result['passed'] = False
        result['whole_run_memory'] = {k:v for k,v in resource.items() if k != 'samples'}
        (self.directory / 'whole-run-memory.json').write_text(json.dumps(resource, indent=2), encoding='utf-8')
        return result


if __name__ == '__main__':
    verify_launch.Verification = MeasuredVerification
    args = verify_launch.build_parser(description=__doc__).parse_args()
    args.reliability = True
    raise SystemExit(verify_launch.main(args))
