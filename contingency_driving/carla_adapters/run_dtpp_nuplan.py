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
ap.add_argument('--data_path', default=os.path.join(NUP, 'nuplan-v1.1', 'splits', 'mini')); ap.add_argument('--map_path', default=os.path.join(NUP, 'maps'))
ap.add_argument('--model_path', default='base_model.pth'); ap.add_argument('--test_type', default='closed_loop_reactive_agents')
ap.add_argument('--device', default='cuda'); ap.add_argument('--scenarios_per_type', type=int, default=2); ap.add_argument('--types', default='', help='comma list to restrict scenario types')
ap.add_argument('--limit_total', type=int, default=0)
args = ap.parse_args()

experiment_name = args.test_type; job_name = 'DTPP_planner'; experiment = f"{experiment_name}/{job_name}/{datetime.datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}"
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
t0 = time.time(); dtpp_test.build_simulation(experiment_name, planner, scenarios, output_dir, simulation_dir, metric_dir)
main_callbacks.on_run_simulation_end()
print(f'=== done in {time.time() - t0:.0f}s; logs under {os.path.join(DTPP, output_dir, simulation_dir)}', flush=True)
