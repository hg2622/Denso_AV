CONTINGENCY DRIVING  (carla_ws/contingency_driving)
====================================================
Three "plan against several futures at once" pipelines, cloned here unmodified, plus CARLA adapters in carla_adapters/.
All adapters read a CARLA free-roam log (RIFT/scripts/freeroam.py --log X.npz: every car's pose at 10 Hz, which cars the
RIFT policy drove) and the town's OpenDRIVE map (cached once in carla_adapters/map_cache/<Town>.pkl; a CARLA server is
only needed to build that cache). The other cars replay the log; the ego is driven by the planner under test.

DTPP   https://github.com/MCZhi/DTPP          ICRA'24, Huang (NTU) / Karkus, Ivanovic, Chen, Pavone (NVIDIA)
  "Differentiable joint conditional prediction and cost evaluation for tree policy planning"
  Idea: build a TREE of ego trajectories (3 s branches, then 8 s), and for every branch predict how the 10 nearest cars
  respond to THAT branch (conditional prediction); a learned scorer ranks branches by those predictions; pick the best.
  Checkpoint shipped: DTPP/base_model.pth (nuPlan-trained). Needs the nuPlan devkit only for data; the adapter replaces it.
  Adapter: carla_adapters/dtpp_carla.py (env dtpp, py3.10, torch 2.8 cu128). Kept: encoder/decoder, spline trajectory
  generator, two-stage tree, scorer, selection rule. Replaced: nuPlan vector map -> OpenDRIVE lanes/route lanes, nuPlan
  tracked objects -> log agents, nuPlan roadblock path search -> OpenDRIVE successor search (same Bezier + spline refinement
  and the same path cost). dtpp_shim/common_utils.py supplies the Pacifica constants their model files import.
  Closed loop: the ego takes the chosen branch's own pose, speed and acceleration at +0.1 s each step (nuPlan's tracker
  follows the planned velocity profile; deriving speed from the first 0.1 s of position freezes it, because every spline
  profile starts with the current speed and acceleration). Because the log is non-reactive, a logged car whose next pose
  would have the (now slower) ego directly ahead in its lane pauses its replay instead of driving through the ego; it stays
  on its logged path ("followers yielding" counter in the video). Result on rift5, 30 s: 0 ego collisions, 0.3 s per plan.
  Video: candidate paths, the whole scored tree (colour = learned score), first-stage branches, the chosen branch, the
  conditional predictions for the chosen branch (orange dashed) against the cars' logged paths (green).

MIND   https://github.com/HKUST-Aerial-Robotics/MIND   arXiv 2408.13742, Li, Zhang, Liu, Shen (HKUST)
  "Multi-modal Integrated prediction aNd Decision-making with adaptive interaction modality exploration"
  Idea: a scene predictor (SIMPL) gives joint multi-modal futures for all cars; AIME branches a SCENARIO TREE only where the
  interaction modality actually splits (adaptive branching, bounded uncertainty per branch); an iLQR contingency optimiser
  then solves one ego TRAJECTORY TREE that shares a trunk and branches per scenario; the first control is executed.
  Checkpoint shipped: MIND/planners/mind/check_points/20240121-172745.tar (Argoverse 2). Has its own closed-loop simulator
  (nonreactive replay of the other agents), which is exactly what a CARLA log provides.
  Adapter: carla_adapters/mind_carla.py (env mind, py3.10, torch 2.8 cu128, Theano 1.0.5 for their iLQR autodiff, with
  NumPy's removed aliases restored at import). Kept: scenario tree + AIME, network, iLQR trajectory tree, replay agents,
  kinematic ego, their renderer. Replaced: Argoverse lane graph -> OpenDRIVE segments with the same 15 m / 10-node cut and
  the same per-node attributes (lane type, intersection, crossable left/right from marking types, has-neighbour flags),
  semantic/target lanes -> chains of OpenDRIVE segments (the ego's target lane follows what the logged ego actually drove),
  Argoverse map drawing -> OpenDRIVE boundaries. MIND runs at 0.02 s with 10 Hz replanning, as in their demos.
  Replay followers yield exactly as in the DTPP adapter (a logged car whose next pose has the ego right ahead in its lane
  pauses on its logged path); without it a replayed car rams the MIND ego from behind, the iLQR swerves into a loop, the
  ego leaves its target lane and every predicted scene is pruned (their "No end node" assertion, which stops their own
  simulator; the adapter keeps the last control for that 0.1 s and replans). MIND is slow here: 3 to 6 s per plan (Theano
  iLQR on CPU), 25 s of driving takes about 15 min.
  Video: their own drawing: light-blue bands = scenario tree (predicted futures with covariance, branching where modes
  split), darker band = ego trajectory tree, green = target lane, purple = recent history.

LIVE IN CARLA (carla_adapters/dtpp_live.py, mind_live.py, shared live_common.py; planner code in dtpp_core.py / mind_core.py)
  The log-replay scripts above are matplotlib renders of a recorded CARLA run (made while the server could not start). The live
  scripts run the same planner code inside CARLA: the ego is a CARLA vehicle with physics, Traffic-Manager cars react to it, and
  the clip is a top-down camera with the planner's outputs drawn into the world (DTPP: candidate paths, scored tree, chosen
  branch, conditional predictions; MIND: scenario tree, ego trajectory tree, target lane). Traffic is set to ~45 km/h (Town05
  limits are 30 km/h) so it flows near the planners' targets, as the data they were trained on does.
  DTPP is timid by construction of its released scorer (weights: speed 0.27, |acc| 0.62, jerk 0.51, four learned interaction
  features ~2.6 each): offline with synthetic inputs, from 3 m/s on an EMPTY road it chooses only 15 km/h after 8 s, and with a
  car 60 m ahead at 8 m/s it chooses to stop; at 10 m/s on an empty road it holds 36-40 km/h, never the 13 m/s limit. In traffic
  it therefore follows at a distance, over-brakes when catching up and recovers slowly. The feature construction was checked
  against nuPlan's (column orders, frames, traffic-light one-hot), so this is the model, not the adapter.
  MIND live runs at its own 10 Hz planning rate with CARLA waiting for each plan (3-6 s).

NATIVE RUNS (each method in its own simulator, untouched code and data)
  MIND: run_mind_native.py wraps their run_sim.py on the four Argoverse 2 demo scenarios in MIND/data (nonreactive replay of the
  logged agents, MIND drives the AV). Output: their renderer's .mov per demo.
  DTPP: run_dtpp_nuplan.py is their test.py without the nuBoard server, on nuPlan maps + one nuPlan mini log (see COMMANDS §18
  for where the data came from). nuPlan simulates the ego with an LQR tracker + kinematic bicycle from DTPP's trajectory; agents
  replay the log (nonreactive) or follow IDM (reactive); nuPlan computes its closed-loop metrics. nuplan_render.py turns the
  simulation logs into mp4 (nuBoard is interactive only).
  Note: these two are NOT comparable with each other (different datasets, agents, metrics); each is comparable with its paper.
  Chaos: chaos_scripts.py adds scripted cars around the ego in BOTH native simulators (nuplan_chaos.py observation for DTPP,
  mind_chaos.py agents for MIND): a lead that brakes hard, a cut-in from the left lane, a tailgater, a swerver and an oncoming
  drifter, all placed relative to the planner's ego each step. The scripts are open loop except for a 7 m spacing rule among
  themselves; they do not brake for the ego, so contacts can be the script's doing as well as the planner's. Results are in
  COMMANDS.txt §18.

Drive yourself: nuplan_drive.py (you are the planner inside nuPlan's simulation, DTPP optionally shown as an advisor) and
  mind_drive.py (you are the AV inside MIND's simulator); drive_common.py holds the keyboard model and the pygame view.
  Both are 2D top-down views of real logged traffic, not 3D worlds. Rates in COMMANDS.txt §18.
  Both carry a live score panel (live_metrics.py): nuPlan's closed-loop score with each term as the paper's evaluation computes it
  (and the official devkit engine runs on the finished episode), and the MIND paper's avgSpd / maxAbsAcc / rmsAcc. --driver dtpp
  or --driver mind puts the algorithm at the wheel so you can watch its score form.

BeTop  https://github.com/OpenDriveLab/BeTop   NeurIPS'24, Liu, Chen, Qiao, Lv, Li (OpenDriveLab / NTU)
  "Reasoning multi-agent behavioral topology" (braid theory over future trajectories; BeTopNet = prediction + planning)
  STATUS: NOT RUNNABLE HERE. The repository releases only the Waymo Open Motion Dataset PREDICTION pipeline; the nuPlan
  planning pipeline is listed as done in the README's TODO but is not in the repo, and the single release ("womd") ships
  only intention-point cluster files (vehicle_6.pkl, pedestrian_6.pkl, cyclist_6.pkl, cluster_64_center_dict.pkl), no model
  weights. Training BeTopNet needs WOMD (3 to 4 TB cached) plus custom CUDA ops (knn/attention from EQNet) built against
  TensorFlow 2.12 / torch 1.12. So there is no checkpoint to adapt. Kept cloned for reference; revisit if weights appear.

Logs used: selected_runs/rift/rift5.npz (Town05 ring road, 5 RIFT cars + 40 Traffic-Manager cars, 90 s).
Outputs: selected_runs/contingency/*.mp4
