/* Course table of contents — the single source of truth for lesson order,
   numbering, titles and filenames. site.js builds the sidebar, titles and
   prev/next links from this list. */
window.COURSE = {
  chapters: [
    { num: 0, title: "Introduction and setup", track: "Start here",
      blurb: "What MuJoCo is, how this course works, and a Python 3.12 environment that will carry over to Ubuntu + ROS 2 Jazzy.",
      lessons: [
        { id: "0.1", title: "Introduction to this course", file: "00-01-introduction.html" },
        { id: "0.2", title: "What is a physics simulator?", file: "00-02-what-is-a-simulator.html" },
        { id: "0.3", title: "What is MuJoCo? A map of the ecosystem", file: "00-03-mujoco-ecosystem.html" },
        { id: "0.4", title: "Choosing Python 3.12 when you have many Pythons", file: "00-04-python-312.html" },
        { id: "0.5", title: "Creating a project environment and installing MuJoCo", file: "00-05-venv-and-install.html" },
        { id: "0.6", title: "Setting up VS Code", file: "00-06-vscode.html" },
        { id: "0.7", title: "Your first simulation", file: "00-07-first-simulation.html" },
        { id: "0.8", title: "Opening the interactive viewer", file: "00-08-first-viewer.html" },
        { id: "0.9", title: "The same setup on Ubuntu 24.04 (for ROS 2 Jazzy)", file: "00-09-ubuntu-setup.html" },
        { id: "0.x", title: "Chapter 0 summary and quiz", file: "00-x-summary.html" }
      ] },
    { num: 1, title: "Just enough Python and NumPy", track: "Foundations",
      blurb: "The Python, NumPy and 3D-math ideas every later lesson leans on: arrays, views vs copies, vectors, frames and quaternions.",
      lessons: [
        { id: "1.1", title: "Python refresher: scripts, functions, loops, f-strings", file: "01-01-python-refresher.html" },
        { id: "1.2", title: "NumPy arrays: shape, dtype, indexing and slicing", file: "01-02-numpy-arrays.html" },
        { id: "1.3", title: "Views vs copies (the bug that bites everyone)", file: "01-03-views-vs-copies.html" },
        { id: "1.4", title: "Vectors and matrices with NumPy", file: "01-04-vectors-matrices.html" },
        { id: "1.5", title: "Coordinate frames and positions", file: "01-05-coordinate-frames.html" },
        { id: "1.6", title: "Rotations: matrices, Euler angles and quaternions", file: "01-06-rotations.html" },
        { id: "1.7", title: "Plotting results with Matplotlib", file: "01-07-plotting.html" },
        { id: "1.x", title: "Chapter 1 summary and quiz", file: "01-x-summary.html" }
      ] },
    { num: 2, title: "MJCF: describing a world in XML", track: "Foundations",
      blurb: "MuJoCo's XML model format, one element at a time: geoms, bodies, joints, inertia, materials, lights, options and defaults.",
      lessons: [
        { id: "2.1", title: "What is MJCF? An XML primer", file: "02-01-mjcf-xml-primer.html" },
        { id: "2.2", title: "The smallest possible model", file: "02-02-smallest-model.html" },
        { id: "2.3", title: "Geoms: shapes and sizes", file: "02-03-geoms.html" },
        { id: "2.4", title: "Bodies and the kinematic tree", file: "02-04-bodies-tree.html" },
        { id: "2.5", title: "Positions and orientations in XML", file: "02-05-pos-orientation.html" },
        { id: "2.6", title: "Joints: hinge, slide, ball and free", file: "02-06-joints.html" },
        { id: "2.7", title: "Mass and inertia", file: "02-07-mass-inertia.html" },
        { id: "2.8", title: "Colors, materials, textures and the skybox", file: "02-08-materials-textures.html" },
        { id: "2.9", title: "Lights", file: "02-09-lights.html" },
        { id: "2.10", title: "Global settings: option, compiler, size", file: "02-10-option-compiler.html" },
        { id: "2.11", title: "Default classes: writing DRY models", file: "02-11-defaults.html" },
        { id: "2.12", title: "Sites and frames", file: "02-12-sites-frames.html" },
        { id: "2.x", title: "Chapter 2 summary and quiz", file: "02-x-summary.html" }
      ] },
    { num: 3, title: "The simulation loop and the Python API", track: "Foundations",
      blurb: "MjModel vs MjData, stepping, generalized coordinates, named access, resets, keyframes, and logging what happened.",
      lessons: [
        { id: "3.1", title: "MjModel and MjData", file: "03-01-mjmodel-mjdata.html" },
        { id: "3.2", title: "Stepping time: mj_step and the timestep", file: "03-02-mj-step.html" },
        { id: "3.3", title: "Generalized coordinates: qpos, qvel, nq and nv", file: "03-03-generalized-coords.html" },
        { id: "3.4", title: "Named access: finding things by name", file: "03-04-named-access.html" },
        { id: "3.5", title: "World-frame quantities: xpos, xquat, xmat", file: "03-05-global-quantities.html" },
        { id: "3.6", title: "mj_forward, resets and setting initial state", file: "03-06-forward-reset.html" },
        { id: "3.7", title: "Keyframes", file: "03-07-keyframes.html" },
        { id: "3.8", title: "Logging and plotting a simulation", file: "03-08-logging-plotting.html" },
        { id: "3.9", title: "Inspecting and saving models", file: "03-09-inspect-save.html" },
        { id: "3.x", title: "Chapter 3 summary and quiz", file: "03-x-summary.html" }
      ] },
    { num: 4, title: "Seeing your simulation: viewers, cameras, rendering", track: "Foundations",
      blurb: "Interactive viewing, running your own loop with a passive viewer, cameras in XML and code, offscreen images, videos, depth and overlays.",
      lessons: [
        { id: "4.1", title: "The interactive viewer and MuJoCo Studio", file: "04-01-interactive-viewer.html" },
        { id: "4.2", title: "Passive viewer: your loop, live picture", file: "04-02-passive-viewer.html" },
        { id: "4.3", title: "Running in real time", file: "04-03-real-time.html" },
        { id: "4.4", title: "Cameras in XML: fixed, tracking and targeting", file: "04-04-xml-cameras.html" },
        { id: "4.5", title: "Controlling the viewer camera from code", file: "04-05-viewer-camera-code.html" },
        { id: "4.6", title: "Offscreen rendering with mujoco.Renderer", file: "04-06-offscreen-renderer.html" },
        { id: "4.7", title: "Recording videos", file: "04-07-videos.html" },
        { id: "4.8", title: "Depth and segmentation images", file: "04-08-depth-segmentation.html" },
        { id: "4.9", title: "Visualization options and drawing your own markers", file: "04-09-vis-options-markers.html" },
        { id: "4.x", title: "Chapter 4 summary and quiz", file: "04-x-summary.html" }
      ] },
    { num: 5, title: "Actuators, sensors and your first controllers", track: "Core",
      blurb: "Making things move on purpose: actuator types, data.ctrl, a hand-written PD controller, sensors, tendons and equality constraints.",
      lessons: [
        { id: "5.1", title: "Actuators: motor, position, velocity and general", file: "05-01-actuators.html" },
        { id: "5.2", title: "Sending commands: data.ctrl and control loops", file: "05-02-ctrl-loops.html" },
        { id: "5.3", title: "Writing a PD controller by hand", file: "05-03-pd-controller.html" },
        { id: "5.4", title: "Sensors and sensordata", file: "05-04-sensors.html" },
        { id: "5.5", title: "Sensor noise and an IMU", file: "05-05-noise-imu.html" },
        { id: "5.6", title: "Tendons", file: "05-06-tendons.html" },
        { id: "5.7", title: "Equality constraints: weld, connect and joint", file: "05-07-equality.html" },
        { id: "5.x", title: "Chapter 5 summary and quiz", file: "05-x-summary.html" }
      ] },
    { num: 6, title: "Contacts, friction and numerical stability", track: "Core",
      blurb: "How MuJoCo's soft contacts work, collision filtering, friction, reading contact forces, integrators and why simulations explode.",
      lessons: [
        { id: "6.1", title: "How MuJoCo thinks about contact", file: "06-01-contact-model.html" },
        { id: "6.2", title: "Collision filtering: contype, conaffinity, exclude", file: "06-02-collision-filtering.html" },
        { id: "6.3", title: "Friction and condim", file: "06-03-friction.html" },
        { id: "6.4", title: "Soft contacts: solref and solimp", file: "06-04-solref-solimp.html" },
        { id: "6.5", title: "Reading contacts and contact forces", file: "06-05-reading-contacts.html" },
        { id: "6.6", title: "Integrators, timesteps and exploding simulations", file: "06-06-integrators-stability.html" },
        { id: "6.7", title: "Speed: profiling and performance tips", file: "06-07-performance.html" },
        { id: "6.x", title: "Chapter 6 summary and quiz", file: "06-x-summary.html" }
      ] },
    { num: 7, title: "Building models in code with MjSpec", track: "Core",
      blurb: "Create, edit and combine models from Python instead of hand-writing XML — the foundation for procedural arenas.",
      lessons: [
        { id: "7.1", title: "Why build models in code?", file: "07-01-why-mjspec.html" },
        { id: "7.2", title: "Creating bodies, geoms and joints with MjSpec", file: "07-02-mjspec-basics.html" },
        { id: "7.3", title: "Loading, editing and recompiling XML", file: "07-03-edit-recompile.html" },
        { id: "7.4", title: "Attaching one model to another", file: "07-04-attach.html" },
        { id: "7.5", title: "Procedural worlds: grids, random obstacles, terrain", file: "07-05-procedural-worlds.html" },
        { id: "7.x", title: "Chapter 7 summary and quiz", file: "07-x-summary.html" }
      ] },
    { num: 8, title: "Assets, meshes and building arenas", track: "Core",
      blurb: "Meshes, textures, heightfields, include files, loading URDFs, and assembling your own reusable arena.",
      lessons: [
        { id: "8.1", title: "Meshes: STL and OBJ files", file: "08-01-meshes.html" },
        { id: "8.2", title: "Collision meshes vs visual meshes", file: "08-02-collision-visual.html" },
        { id: "8.3", title: "Heightfield terrain", file: "08-03-heightfields.html" },
        { id: "8.4", title: "Splitting models into files with include", file: "08-04-include.html" },
        { id: "8.5", title: "Loading URDF files (the ROS format)", file: "08-05-urdf.html" },
        { id: "8.6", title: "Project: a reusable arena", file: "08-06-arena-project.html" },
        { id: "8.x", title: "Chapter 8 summary and quiz", file: "08-x-summary.html" }
      ] },
    { num: 9, title: "MuJoCo Menagerie: real robot models", track: "Robots",
      blurb: "Using DeepMind's curated library of real robots: structure, exploring an unknown model, and dropping robots into your own arenas.",
      lessons: [
        { id: "9.1", title: "What is MuJoCo Menagerie?", file: "09-01-menagerie-intro.html" },
        { id: "9.2", title: "Exploring an unknown robot model", file: "09-02-exploring-a-robot.html" },
        { id: "9.3", title: "Driving a robot arm: the Franka Panda", file: "09-03-franka-panda.html" },
        { id: "9.4", title: "Putting Menagerie robots in your own arena", file: "09-04-robots-in-arena.html" },
        { id: "9.x", title: "Chapter 9 summary and quiz", file: "09-x-summary.html" }
      ] },
    { num: 10, title: "Manipulation and control", track: "Robots",
      blurb: "Forward kinematics, Jacobians, inverse kinematics, gravity compensation, impedance control, grippers and a pick-and-place project.",
      lessons: [
        { id: "10.1", title: "Forward kinematics and end-effector sites", file: "10-01-forward-kinematics.html" },
        { id: "10.2", title: "Jacobians", file: "10-02-jacobians.html" },
        { id: "10.3", title: "Inverse kinematics with damped least squares", file: "10-03-inverse-kinematics.html" },
        { id: "10.4", title: "Joint-space control and gravity compensation", file: "10-04-gravity-compensation.html" },
        { id: "10.5", title: "Operational-space and impedance control", file: "10-05-impedance-control.html" },
        { id: "10.6", title: "Grippers and grasping", file: "10-06-grippers.html" },
        { id: "10.7", title: "Project: pick and place", file: "10-07-pick-and-place.html" },
        { id: "10.8", title: "A map of famous control algorithms (with links)", file: "10-08-control-algorithms-map.html" },
        { id: "10.x", title: "Chapter 10 summary and quiz", file: "10-x-summary.html" }
      ] },
    { num: 11, title: "Drones", track: "Robots — drones",
      blurb: "How MuJoCo models a multirotor, building a quadrotor from scratch, hover, attitude and position control, Menagerie drones, aerodynamics and an obstacle course.",
      lessons: [
        { id: "11.1", title: "How a quadrotor is modelled in MuJoCo", file: "11-01-quadrotor-modelling.html" },
        { id: "11.2", title: "Building a quadrotor from scratch", file: "11-02-build-quadrotor.html" },
        { id: "11.3", title: "Hovering: altitude control", file: "11-03-hover.html" },
        { id: "11.4", title: "Attitude control and the motor mixer", file: "11-04-attitude-mixer.html" },
        { id: "11.5", title: "Position control and waypoints", file: "11-05-position-waypoints.html" },
        { id: "11.6", title: "Menagerie drones: Skydio X2 and Crazyflie 2", file: "11-06-menagerie-drones.html" },
        { id: "11.7", title: "Drone sensors: IMU, rangefinder and an FPV camera", file: "11-07-drone-sensors.html" },
        { id: "11.8", title: "Wind, drag and the fluid model", file: "11-08-wind-drag.html" },
        { id: "11.9", title: "Project: flying an obstacle course", file: "11-09-obstacle-course.html" },
        { id: "11.x", title: "Chapter 11 summary and quiz", file: "11-x-summary.html" }
      ] },
    { num: 12, title: "Legged robots (a first look)", track: "Robots",
      blurb: "Loading a quadruped, holding a stance with PD control, and why walking is usually learned rather than hand-coded.",
      lessons: [
        { id: "12.1", title: "Loading a quadruped: Unitree Go2", file: "12-01-unitree-go2.html" },
        { id: "12.2", title: "Standing up with PD control", file: "12-02-standing.html" },
        { id: "12.3", title: "Why walking is hard (and where RL comes in)", file: "12-03-why-walking-is-hard.html" },
        { id: "12.x", title: "Chapter 12 summary and quiz", file: "12-x-summary.html" }
      ] },
    { num: 13, title: "Reinforcement learning with MuJoCo: an overview", track: "Context: RL",
      blurb: "Not an RL course: what RL with MuJoCo looks like, with a few runnable examples. RL vocabulary mapped onto MuJoCo, Gymnasium environments, writing your own drone-hover env, a first PPO run, and GPU simulation with MJX, MuJoCo Warp and Playground.",
      lessons: [
        { id: "13.1", title: "RL in one page, in MuJoCo terms", file: "13-01-rl-in-one-page.html" },
        { id: "13.2", title: "Gymnasium's built-in MuJoCo environments", file: "13-02-gymnasium-envs.html" },
        { id: "13.3", title: "Writing your own Gymnasium environment", file: "13-03-custom-env.html" },
        { id: "13.4", title: "Training a policy with Stable-Baselines3", file: "13-04-sb3-ppo.html" },
        { id: "13.5", title: "GPU simulation: MJX, MuJoCo Warp and Playground", file: "13-05-gpu-sim.html" },
        { id: "13.x", title: "Chapter 13 summary and quiz", file: "13-x-summary.html" }
      ] },
    { num: 14, title: "Bridge to ROS 2 Jazzy", track: "Ubuntu + ROS 2",
      blurb: "How MuJoCo fits into a ROS 2 system: architecture choices, a minimal rclpy bridge node, URDF/MJCF round trips and ros2_control.",
      lessons: [
        { id: "14.1", title: "MuJoCo and ROS 2: the big picture", file: "14-01-big-picture.html" },
        { id: "14.2", title: "Python environments on Ubuntu with ROS 2", file: "14-02-ubuntu-ros-python.html" },
        { id: "14.3", title: "A minimal MuJoCo ↔ ROS 2 bridge node", file: "14-03-bridge-node.html" },
        { id: "14.4", title: "URDF ↔ MJCF: keeping one robot description", file: "14-04-urdf-mjcf.html" },
        { id: "14.5", title: "ros2_control with MuJoCo", file: "14-05-ros2-control.html" },
        { id: "14.x", title: "Chapter 14 summary and quiz", file: "14-x-summary.html" }
      ] },
    { num: 15, title: "MuJoCo 4: what changed and moving from 3.x", track: "Version guide",
      blurb: "What MuJoCo 4 introduced, and how to read and port the many MuJoCo 3.x tutorials, papers and repos you will find online.",
      lessons: [
        { id: "15.1", title: "MuJoCo's version history in one page", file: "15-01-version-history.html" },
        { id: "15.2", title: "What's new in MuJoCo 4", file: "15-02-whats-new.html" },
        { id: "15.3", title: "Porting MuJoCo 3.x code and models", file: "15-03-porting.html" },
        { id: "15.4", title: "Reading older tutorials (mujoco-py, dm_control, 2.x/3.x)", file: "15-04-older-tutorials.html" }
      ] },
    { num: 16, title: "GPU simulation in depth: MJX and MuJoCo Warp", track: "GPU",
      blurb: "How batched GPU simulation works, what changes in a Menagerie _mjx model and why, what MJX and Warp support, making your own models GPU-friendly, writing and verifying batched scripts, and 4,096 drones on your GPU.",
      lessons: [
        { id: "16.1", title: "How GPU simulation works", file: "16-01-how-gpu-sim-works.html" },
        { id: "16.2", title: "Anatomy of an _mjx model: what changed and why", file: "16-02-anatomy-of-mjx-models.html" },
        { id: "16.3", title: "What MJX and MuJoCo Warp support", file: "16-03-feature-support.html" },
        { id: "16.4", title: "Making your own model GPU-friendly", file: "16-04-gpu-friendly-models.html" },
        { id: "16.5", title: "Writing batched simulation scripts", file: "16-05-batched-scripts.html" },
        { id: "16.6", title: "Verifying GPU results against the CPU", file: "16-06-verify-gpu-vs-cpu.html" },
        { id: "16.7", title: "Debugging, memory and speed on a 4 GB GPU", file: "16-07-debug-memory-speed.html" },
        { id: "16.8", title: "Project: 4,096 randomized drones on Warp", file: "16-08-drone-swarm-project.html" },
        { id: "16.x", title: "Chapter 16 summary and quiz", file: "16-x-summary.html" }
      ] },
    { num: 17, title: "Building your own viewer: classic, notebook and MuJoCo Studio", track: "After the basics",
      blurb: "Choosing a viewer, a clean classic viewer with your own overlays, notebook-style rendering in depth, fog and haze for drone scenes, and MuJoCo Studio from Python: plugins, Dear ImGui panels and the browser viewer.",
      lessons: [
        { id: "17.1", title: "Choosing a viewer", file: "17-01-choosing-a-viewer.html" },
        { id: "17.2", title: "A clean classic viewer with your own overlays", file: "17-02-custom-classic-viewer.html" },
        { id: "17.3", title: "Notebook (Colab) style in depth", file: "17-03-notebook-style.html" },
        { id: "17.4", title: "Atmosphere: fog, haze and light for drone scenes", file: "17-04-fog-haze-light.html" },
        { id: "17.5", title: "MuJoCo Studio from Python", file: "17-05-studio-from-python.html" },
        { id: "17.6", title: "Studio plugins: a minimal viewport", file: "17-06-studio-plugins.html" },
        { id: "17.7", title: "Dear ImGui panels in Studio", file: "17-07-imgui-panels.html" },
        { id: "17.8", title: "Studio in the browser", file: "17-08-studio-web.html" },
        { id: "17.9", title: "Project: one dashboard, two viewers", file: "17-09-dashboard-project.html" },
        { id: "17.x", title: "Chapter 17 summary and quiz", file: "17-x-summary.html" }
      ] },
    { num: "A", title: "Appendices", track: "Reference",
      blurb: "Cheat sheets and troubleshooting to keep open while you work.",
      lessons: [
        { id: "A.1", title: "MJCF cheat sheet", file: "A-1-mjcf-cheatsheet.html" },
        { id: "A.2", title: "Python API cheat sheet", file: "A-2-python-cheatsheet.html" },
        { id: "A.3", title: "Troubleshooting common errors", file: "A-3-troubleshooting.html" },
        { id: "A.4", title: "Further resources", file: "A-4-resources.html" }
      ] }
  ]
};

/* Local-only chapters. On your own copy (localhost or file://), assets/toc.local.js may add chapters that are
   git-ignored and never published; it calls COURSE.addLocalChapter({...}) for each one. Missing file = no-op. */
window.COURSE.addLocalChapter = function (ch) {
  var list = window.COURSE.chapters, i = 0;
  while (i < list.length && typeof list[i].num === "number") i++;   // keep appendices ("A") last
  ch.local = true;
  list.splice(i, 0, ch);
};
if (!/\.github\.io$/i.test(location.hostname) && document.currentScript) {
  document.write('<script src="' + document.currentScript.src.replace(/toc\.js(\?.*)?$/, "toc.local.js") +
                 '" onerror="void 0"><\/script>');
}
