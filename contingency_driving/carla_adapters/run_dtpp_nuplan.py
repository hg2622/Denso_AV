"""Run DTPP's OWN nuPlan closed-loop test (their test.py: nuPlan devkit simulation, LQR tracker + kinematic bicycle ego,
log-replay or IDM agents, nuPlan metrics) on the nuPlan mini log we have, without launching the blocking nuBoard server.

    ~/miniconda3/envs/nuplan/bin/python contingency_driving/carla_adapters/run_dtpp_nuplan.py --test_type closed_loop_reactive_agents --scenarios_per_type 2

Everything in the simulation is theirs/nuPlan's; this file only replaces test.py's main() tail (no nuBoard) and points at
contingency_driving/nuplan/hf/nuplan_data. Logs land in DTPP/testing_log/<test_type>/DTPP_planner/<time>/simulation/...
(render them with nuplan_render.py).
"""
import argparse, datetime, os, pathlib, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); DTPP = os.path.abspath(os.path.join(HERE, '..', 'DTPP')); NUP = os.path.abspath(os.path.join(HERE, '..', 'nuplan', 'hf', 'nuplan_data'))
os.chdir(DTPP); sys.path.insert(0, DTPP)
os.environ.setdefault('NUPLAN_DATA_ROOT', NUP); os.environ.setdefault('NUPLAN_MAPS_ROOT', os.path.join(NUP, 'maps')); os.environ.setdefault('NUPLAN_EXP_ROOT', os.path.join(DTPP, 'testing_log'))
import yaml, torch
import test as dtpp_test   # their test.py (module-level: imports only)
from common_utils import *  # noqa: F401,F403
from planner import Planner
from nuplan.planning.utils.multithreading.worker_parallel import SingleMachineParallelExecutor
from nuplan.planning.scenario_builder.scenario_filter import ScenarioFilter
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_builder import NuPlanScenarioBuilder
from nuplan.planning.scenario_builder.nuplan_db.nuplan_scenario_utils import ScenarioMapping
from nuplan.planning.simulation.main_callback.metric_aggregator_callback import MetricAggregatorCallback
from nuplan.planning.simulation.main_callback.metric_file_callback import MetricFileCallback
from nuplan.planning.simulation.main_callback.multi_main_callback import MultiMainCallback
from nuplan.planning.simulation.main_callback.metric_summary_callback import MetricSummaryCallback

ap = argparse.ArgumentParser()
ap.add_argument('--split', default='mini'); ap.add_argument('--data_path', default=''); ap.add_argument('--map_path', default=os.path.join(NUP, 'maps'))
ap.add_argument('--model_path', default='base_model.pth'); ap.add_argument('--test_type', default='closed_loop_reactive_agents')
ap.add_argument('--device', default='cuda'); ap.add_argument('--scenarios_per_type', type=int, default=2); ap.add_argument('--types', default='', help='comma list to restrict scenario types')
ap.add_argument('--limit_total', type=int, default=0)
ap.add_argument('--chaos', default='', help='comma list of scripted cars (lead_brake,cut_in,tailgater,swerver,oncoming_drift or all) added around the ego; log agents replayed')
ap.add_argument('--no_log_agents', action='store_true', help='with --chaos: only the scripted cars, no replayed traffic')
args = ap.parse_args(); args.data_path = args.data_path or os.path.join(NUP, 'nuplan-v1.1', 'splits', args.split)

experiment_name = args.test_type if not args.chaos else 'closed_loop_nonreactive_agents'; job_name = 'DTPP_planner' if not args.chaos else 'DTPP_chaos'; experiment = f"{experiment_name}/{job_name}/{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
output_dir = f"testing_log/{experiment}"; simulation_dir = "simulation"; metric_dir = "metrics"; aggregator_metric_dir = "aggregator_metric"
torch.set_grad_enabled(False); planner = Planner(model_path=args.model_path, device=args.device)
metric_aggregators = build_metrics_aggregators(experiment_name, output_dir, aggregator_metric_dir)  # noqa: F405
metric_save_path = f"{output_dir}/{metric_dir}"
main_callbacks = MultiMainCallback([
    MetricFileCallback(metric_file_output_path=metric_save_path, scenario_metric_paths=[metric_save_path], delete_scenario_metric_files=True),
    MetricAggregatorCallback(metric_save_path, metric_aggregators),
    MetricSummaryCallback(metric_save_path=metric_save_path, metric_aggregator_save_path=f"{output_dir}/{aggregator_metric_dir}", summary_output_path=f"{output_dir}/summary", num_bins=20, pdf_file_name='summary.pdf')])
main_callbacks.on_run_simulation_start()
dtpp_test.build_simulation_experiment_folder(output_dir, simulation_dir, metric_dir, aggregator_metric_dir)
print('Extracting scenarios...', flush=True)
scenario_mapping = ScenarioMapping(scenario_map=get_scenario_map(), subsample_ratio_override=0.5)  # noqa: F405
builder = NuPlanScenarioBuilder(args.data_path, args.map_path, None, None, "nuplan-maps-v1.0", scenario_mapping=scenario_mapping)
params = list(get_filter_parameters(args.scenarios_per_type, args.limit_total or None))  # noqa: F405
if args.types: params[0] = args.types.split(',')
scenario_filter = ScenarioFilter(*params)
scenarios = builder.get_scenarios(scenario_filter, SingleMachineParallelExecutor(use_process_pool=False))
print(f'{len(scenarios)} scenarios: ' + ', '.join(sorted(set(s.scenario_type for s in scenarios))), flush=True)
t0 = time.time()
if args.chaos:
    # their build_simulation with the observation swapped for ChaosObservation (ego controller, callbacks, metrics identical)
    from nuplan_chaos import ChaosObservation
    from chaos_scripts import ChaosScripts
    kinds = list(ChaosScripts.KINDS) if args.chaos == 'all' else args.chaos.split(',')
    from nuplan.planning.simulation.controller.two_stage_controller import TwoStageController
    from nuplan.planning.simulation.controller.tracker.lqr import LQRTracker
    from nuplan.planning.simulation.controller.motion_model.kinematic_bicycle import KinematicBicycleModel
    from nuplan.planning.simulation.simulation_time_controller.step_simulation_time_controller import StepSimulationTimeController
    from nuplan.planning.simulation.callback.simulation_log_callback import SimulationLogCallback
    from nuplan.planning.simulation.callback.metric_callback import MetricCallback
    from nuplan.planning.simulation.callback.multi_callback import MultiCallback
    from nuplan.planning.simulation.simulation import Simulation
    from nuplan.planning.simulation.simulation_setup import SimulationSetup
    from nuplan.planning.simulation.runner.simulations_runner import SimulationRunner
    from tqdm import tqdm
    metric_engine = build_metrics_engine(experiment_name, output_dir, metric_dir); reports = []  # noqa: F405
    for scenario in tqdm(scenarios, desc='Running chaos simulation'):
        tracker = LQRTracker(q_longitudinal=[10.0], r_longitudinal=[1.0], q_lateral=[1.0, 10.0, 0.0], r_lateral=[1.0], discretization_time=0.1, tracking_horizon=10,
                             jerk_penalty=1e-4, curvature_rate_penalty=1e-2, stopping_proportional_gain=0.5, stopping_velocity=0.2)
        ego_controller = TwoStageController(scenario, tracker, KinematicBicycleModel(get_pacifica_parameters()))  # noqa: F405
        observations = ChaosObservation(scenario, kinds, keep_log_agents=not args.no_log_agents)
        setup = SimulationSetup(time_controller=StepSimulationTimeController(scenario), observations=observations, ego_controller=ego_controller, scenario=scenario)
        sim = Simulation(simulation_setup=setup, callback=MultiCallback([MetricCallback(metric_engine=metric_engine), SimulationLogCallback(output_dir, simulation_dir, 'msgpack')]))
        reports.append(SimulationRunner(sim, planner).run())
    save_runner_reports(reports, output_dir, 'runner_reports')  # noqa: F405
    print(f'chaos [{",".join(kinds)}]: {sum(r.succeeded for r in reports)}/{len(reports)} simulations succeeded', flush=True)
    for r in reports:
        if not r.succeeded: print('  failed:', r.scenario_name, r.error_message[:300] if r.error_message else '')
else:
    dtpp_test.build_simulation(experiment_name, planner, scenarios, output_dir, simulation_dir, metric_dir)
main_callbacks.on_run_simulation_end()
print(f'=== done in {time.time() - t0:.0f}s; logs under {os.path.join(DTPP, output_dir, simulation_dir)}', flush=True)
