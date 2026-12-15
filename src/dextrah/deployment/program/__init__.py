"""Transport-neutral pieces of a program-task robot deployment.

``schema`` loads and validates the run's ``deployment_plan.json``;
``scaffold`` rebuilds the trained env cfg Kit-free and pins the frozen ports;
``ports`` derives buffer specs from the plan; ``host`` builds the plan's robot
processes as one program and ticks it; ``robot_loop`` paces a host on a plant's clock;
``sim_worker`` is the program sim plant, the
plan's ``sim`` process served over the episodic SHM region and its camera and
TacMap streams; ``feeds`` reads that TacMap stream on the robot side (the camera
feeds are ``dextrah.deployment.camera_feeds``); ``launch`` is a program run's half of
the deploy launcher (its refusals and the sim, robot and viser process
commands) and the program robot process. Nothing
is imported here, so each module costs only its own imports.
"""
