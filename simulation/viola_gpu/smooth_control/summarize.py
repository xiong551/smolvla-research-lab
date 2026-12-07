"""Compare actual motion with duration and task outcome kept visible."""
import argparse
import json
from pathlib import Path
import numpy as np
from diagnose import metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--trial', type=Path, required=True)
    parser.add_argument('--diagnosis', type=Path, required=True)
    args = parser.parse_args()
    root = args.trial.parent
    inputs = {'previous_lqr': root / 'classical_controller_v1/lqr',
              'gentle': args.trial / 'gentle', 'firm': args.trial / 'firm'}
    results = {}
    traces = {}
    for name, folder in inputs.items():
        episode = json.loads((folder / 'episode.json').read_text())
        rows = [json.loads(line) for line in (folder / 'steps.jsonl').read_text().splitlines()]
        actual = np.array([r['observation']['q_rad'] for r in rows], dtype=np.float64)
        motion = metrics(actual, .067)
        # These normalized ratios help distinguish added time from changed
        # shape, but cannot make different closed-loop trajectories identical.
        motion['acceleration_rms_divided_by_speed_rms_per_second'] = motion['joint_acceleration_rms_rad_s2'] / motion['joint_velocity_rms_rad_s']
        motion['jerk_rms_divided_by_speed_rms_per_second2'] = motion['joint_jerk_rms_rad_s3'] / motion['joint_velocity_rms_rad_s']
        record = {k: episode[k] for k in ('model_id', 'combination_key', 'completed', 'success', 'control_steps', 'episode_wall_seconds', 'simulated_episode_seconds', 'model_predictions')}
        record.update(motion=motion, source=str(folder), historical_reused=(name == 'previous_lqr'))
        results[name] = record
        traces[name] = actual
    old = results['previous_lqr']
    after = results['gentle']
    def reduction(field):
        return 100 * (1 - after['motion'][field] / old['motion'][field])
    report = {'results': results, 'selected_development_candidate': 'gentle',
              'measured_reductions_percent': {key: reduction(key) for key in (
                  'joint_acceleration_rms_rad_s2', 'joint_jerk_rms_rad_s3',
                  'peak_joint_acceleration_rad_s2', 'peak_joint_velocity_rad_s',
                  'acceleration_rms_divided_by_speed_rms_per_second',
                  'jerk_rms_divided_by_speed_rms_per_second2')},
              'simulation_duration_increase_percent': 100 * (after['simulated_episode_seconds'] / old['simulated_episode_seconds'] - 1),
              'comparability': 'Historical baseline and one development seed; same actual-position differencing at 67ms. Closed-loop paths/duration differ. Higher GPU load and split GPUs invalidate same-load timing inference.',
              'cause_evidence': str(args.diagnosis / 'historical_diagnosis.json'),
              'fixed_input_control_diagnostic': str(args.diagnosis / 'summary.json'),
              'limit_scope': 'Ruckig bounds its commanded trajectory; contacts and position-servo dynamics can exceed reference acceleration/jerk.',
              'failure_preserved': 'The firm setting reaches 225 actions without lifting; lower roughness alone is not success.',
              'real_robot_connected': False}
    (args.trial / 'comparison_report.json').write_text(json.dumps(report, indent=2))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5), constrained_layout=True)
    colors = {'previous_lqr': '#d05a3d', 'gentle': '#18857c'}
    for name in ('previous_lqr', 'gentle'):
        q = traces[name]
        time = np.arange(1, len(q) + 1) * .067
        velocity = np.diff(q, axis=0) / .067
        acc = np.diff(velocity, axis=0) / .067
        label = 'Previous LQR' if name == 'previous_lqr' else 'LQR + Ruckig, gentle'
        axes[0, 0].plot(time, q[:, 1], color=colors[name], label=label, lw=1.5)
        axes[1, 0].plot(time[2:], acc[:, 1], color=colors[name], label=label, lw=1.3)
    axes[0, 0].set_ylabel('Joint 2 actual position (rad)')
    axes[1, 0].set_ylabel('Joint 2 actual acceleration (rad/s²)')
    for ax in axes[:, 0]:
        ax.set_xlabel('Simulation time (s)')
        ax.grid(alpha=.2)
        ax.legend(fontsize=9)
    names = ['Previous LQR\nsuccess', 'Gentle\nsuccess', 'Firm\nfailed']
    for ax, key, title in [(axes[0, 1], 'joint_jerk_rms_rad_s3', 'Actual joint jerk RMS (rad/s³)'),
                           (axes[1, 1], 'simulated_episode_seconds', 'Simulated episode duration (s)')]:
        vals = [r['motion'][key] if key in r['motion'] else r[key] for r in results.values()]
        bars = ax.bar(names, vals, color=['#d05a3d', '#18857c', '#9a9ca3'], width=.6)
        ax.bar_label(bars, labels=['%.2f' % x for x in vals], padding=3)
        ax.set_title(title, fontsize=11)
        ax.set_ylim(0, max(vals) * 1.22)
        ax.grid(axis='y', alpha=.2)
    fig.suptitle('Motion smoothing: less abrupt motion with added latency\nOne development seed; actual positions sampled at 15Hz', fontsize=13)
    fig.savefig(args.trial / 'motion_comparison.png', dpi=170)
    plt.close(fig)
    print(json.dumps({'reductions': report['measured_reductions_percent'],
                      'duration_increase_percent': report['simulation_duration_increase_percent'],
                      'results': {k: {f: r[f] for f in ('success', 'episode_wall_seconds', 'simulated_episode_seconds')} for k, r in results.items()}}))


if __name__ == '__main__':
    main()
