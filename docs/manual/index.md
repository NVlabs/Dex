# Dex

```{raw} html
<section class="dex-home dex-hero" aria-labelledby="hero-heading">
  <div class="dex-hero-copy">
    <p class="dex-eyebrow">DEXTEROUS MANIPULATION, SIMULATION TO DEPLOYMENT</p>
    <h2 id="hero-heading">Trained to<br><em>deployed.</em></h2>
    <p class="dex-hero-tagline">Compose a task from nodes and train it in Isaac Lab. Zero-code deployment runs the trained program from its recorded plan.</p>
    <p>A Dex task is a program of small nodes in one pull graph. The same nodes train privileged teachers and camera-based students, and deployment rebuilds them from the run's own record: no export step and no glue code between the policy and the robot process.</p>
    <div class="dex-actions">
      <a class="dex-button dex-button-primary" href="quickstart/">Start here <span aria-hidden="true">↗</span></a>
      <a class="dex-button dex-button-quiet" href="#see-the-policies-follow-the-workflow">See the policies <span aria-hidden="true">▶</span></a>
      <a class="dex-button dex-button-quiet" href="../../">Code <span aria-hidden="true">↗</span></a>
    </div>
    <p class="dex-hero-links"><a href="tutorial-deploy/">Zero-code deployment ↗</a><a href="https://research.nvidia.com/labs/dex-robotics/">Developed by the Dex team at NVIDIA ↗</a></p>
  </div>
  <figure class="dex-hero-media">
    <video controls playsinline preload="none" poster="_static/media/rizon-physx-v4.webp" aria-label="Rizon arm with a Sharpa hand lifting an object in PhysX simulation">
      <source src="_static/media/rizon-physx-v4.mp4" type="video/mp4">
      <a href="_static/media/rizon-physx-v4.mp4">Watch Rizon–Sharpa lift</a>.
    </video>
    <figcaption><span>RIZON–SHARPA / LIFT</span><span>Learned policy · PhysX simulation</span></figcaption>
  </figure>
</section>
<div class="dex-package-strip" aria-label="Framework layers">
  <div><a href="https://isaac-sim.github.io/IsaacLab/"><b>Isaac Lab <span aria-hidden="true">↗</span></b> Simulate the world</a><a class="dex-button dex-button-quiet" href="https://github.com/isaac-sim/IsaacLab" aria-label="Isaac Lab on GitHub">GitHub <span aria-hidden="true">↗</span></a></div><i aria-hidden="true">→</i>
  <div><a href="https://nvlabs.github.io/Fabrics/"><b>Fabrics <span aria-hidden="true">↗</span></b> Shape the motion</a><a class="dex-button dex-button-quiet" href="https://github.com/NVlabs/Fabrics" aria-label="Fabrics on GitHub">GitHub <span aria-hidden="true">↗</span></a></div><i aria-hidden="true">→</i>
  <div><a href="https://nvlabs.github.io/DexRL/"><b>DexRL <span aria-hidden="true">↗</span></b> Define the learning</a><a class="dex-button dex-button-quiet" href="https://github.com/NVlabs/DexRL" aria-label="DexRL on GitHub">GitHub <span aria-hidden="true">↗</span></a></div><i aria-hidden="true">→</i>
  <div><span aria-current="page"><b>Dex</b> Build, train and deploy the task</span><a class="dex-button dex-button-quiet" href="https://github.com/NVlabs/Dex" aria-label="Dex on GitHub">GitHub <span aria-hidden="true">↗</span></a></div><i aria-hidden="true">→</i>
  <div><a href="https://nvlabs.github.io/DexScale/"><b>DexScale <span aria-hidden="true">↗</span></b> Run it at scale</a><a class="dex-button dex-button-quiet" href="https://github.com/NVlabs/DexScale" aria-label="DexScale on GitHub">GitHub <span aria-hidden="true">↗</span></a></div>
</div>
```

```{raw} html
<div class="dex-capabilities" aria-label="What Dex enables">
  <a href="tutorial-deploy/"><span class="dex-eyebrow">01 / DEPLOY</span><strong>Deploy the trained run, not a port of it</strong><span>Training records the deployment plan. The launcher rebuilds the same program from it, checks every port and starts the robot process.</span><b>Zero-code deployment ↗</b></a>
  <a href="architecture/"><span class="dex-eyebrow">02 / COMPOSE</span><strong>Build tasks from nodes in a pull graph</strong><span>Nodes declare their inputs; the graph computes only what is pulled. A generic environment drives any task program.</span><b>Architecture ↗</b></a>
  <a href="tutorial-robot/"><span class="dex-eyebrow">03 / EMBODY</span><strong>Define a robot once, use it in any task</strong><span>A robot is one cell that task builders find by its profile name. Kuka-Allegro, Rizon-Sharpa and Droid FR3 ship; a cell declares a fixed or a floating base (the shipped cells are fixed-base).</span><b>Add a robot ↗</b></a>
  <a href="tutorial-sensor/"><span class="dex-eyebrow">04 / SENSE</span><strong>Add sensors as nodes</strong><span>Stereo, wrist and fisheye cameras, depth for training only, the Sharpa tactile map (PhysX) and contact forces are source nodes; a new sensor is one more.</span><b>Add a sensor ↗</b></a>
  <a href="tutorial-task/"><span class="dex-eyebrow">05 / ASSEMBLE</span><strong>Piece a new task together</strong><span>Reuse the scene, sensing, fabric, success and reward parts behind the shipped lift, reposing and insertion families.</span><b>Add a task ↗</b></a>
  <a href="tutorial-adept/"><span class="dex-eyebrow">06 / TRAIN</span><strong>Train with ADEPT</strong><span>Pre-train reposing, post-train an FMB insertion teacher and distill a perceptive student, with Rizon-Sharpa as the running example.</span><b>ADEPT tutorial ↗</b></a>
  <a href="configuration/#randomization-on-a-curriculum"><span class="dex-eyebrow">07 / RANDOMIZE</span><strong>Randomize on a curriculum</strong><span>Physics, actuator gains, state noise and forces, and for cameras materials, textures and lighting; ranges widen as the success rate clears its threshold.</span><b>Randomization ↗</b></a>
  <a href="configuration/"><span class="dex-eyebrow">08 / CONFIGURE</span><strong>Change a run from its recipe</strong><span>Literal YAML recipes, overrides after <code>--</code> and loud refusals for anything undeclared or missing.</span><b>Configuration ↗</b></a>
  <a href="tutorial-backends/"><span class="dex-eyebrow">09 / SWITCH</span><strong>Keep the task, change the simulator</strong><span>Train the same task on PhysX or Newton physics and, independently, render its cameras with RTX or the experimental Newton and OVRTX renderers.</span><b>Physics and rendering ↗</b></a>
  <a class="dex-capability-wide" href="tutorial-dexscale/"><span class="dex-eyebrow">10 / SCALE</span><strong>Disaggregate training with DexScale</strong><span>Simulation workers and DexRL learners run as separate processes that you place and manage independently, exchanging experience through shared GPU storage, and supported settings of a running experiment can change while it trains.</span><b>Scale with DexScale ↗</b></a>
</div>
```

## See the policies. Follow the workflow.

Recorded simulation policies of a Rizon arm with a Sharpa hand. Each one is a
lift task Dex trains; follow the guide to the workflow behind it.

```{raw} html
<div class="dex-gallery">
  <figure>
    <video controls playsinline preload="none" poster="_static/media/rizon-physx-v4.webp" aria-label="Rizon arm with a Sharpa hand lifting an object in PhysX simulation">
      <source src="_static/media/rizon-physx-v4.mp4" type="video/mp4">
      <a href="_static/media/rizon-physx-v4.mp4">Watch Rizon–Sharpa lift in PhysX</a>.
    </video>
    <figcaption><span class="dex-eyebrow">TEACHER</span><strong>Rizon–Sharpa Lift</strong><span>PhysX simulation · geometric fabric.</span><a href="tutorial-recipe/">Run a shipped recipe ↗</a></figcaption>
  </figure>
  <figure>
    <video controls playsinline preload="none" poster="_static/media/rizon-newton.webp" aria-label="Rizon arm with a Sharpa hand lifting an object in Newton simulation">
      <source src="_static/media/rizon-newton.mp4" type="video/mp4">
      <a href="_static/media/rizon-newton.mp4">Watch Rizon–Sharpa lift in Newton</a>.
    </video>
    <figcaption><span class="dex-eyebrow">SAME TASK, NEWTON</span><strong>Rizon–Sharpa Lift — Newton</strong><span>The lifting teacher on Newton physics.</span><a href="tutorial-backends/">Change the physics backend ↗</a></figcaption>
  </figure>
  <figure>
    <video controls playsinline preload="none" poster="_static/readme/rizon-rtx-left-4.17s.webp" aria-label="The left camera of the Rizon–Sharpa stereo student, rendered with RTX">
      <source src="_static/media/rizon-rtx-left.mp4" type="video/mp4">
      <a href="_static/media/rizon-rtx-left.mp4">Watch the student's left camera</a>.
    </video>
    <figcaption><span class="dex-eyebrow">STUDENT VIEW</span><strong>Stereo observations</strong><span>The student's left camera, RTX rendering.</span><a href="tutorial-chain/">Distill a vision student ↗</a></figcaption>
  </figure>
</div>
<p class="dex-media-note">Project recordings of simulation policies. They show the tasks and views the guides train; the guides' bounded commands are exercises, not recipes for reproducing these recordings.</p>
```

## Your first result: a policy you can deploy

The quickstart checks the installation on one GPU with a two-iteration smoke
run, then trains a teacher, plays it, and deploys a student in the sim plant
with nothing but a machine YAML.

```{raw} html
<nav aria-label="First experiment">
  <ol class="dex-learning-steps">
    <li><a href="installation/"><span>01 / PREPARE</span><strong>Install the stack</strong><small>Isaac Lab, DexRL, fabrics and assets</small></a></li>
    <li><a href="quickstart/#check-the-installation"><span>02 / CHECK</span><strong>Smoke a recipe</strong><small>Two iterations, 48 environments</small></a></li>
    <li><a href="tutorial-evaluate/"><span>03 / EVALUATE</span><strong>Play a checkpoint</strong><small>The run supplies task and settings</small></a></li>
    <li><a href="tutorial-deploy/"><span>04 / DEPLOY</span><strong>Run it in the sim plant</strong><small>A machine YAML, no code</small></a></li>
  </ol>
</nav>
```

[Open the quickstart](quickstart.md) ·
[Browse the tutorials](tutorials.md) ·
[Keep the cheat sheet handy](cheat-sheet.md)

## One program, from training to the robot

A task is one `Program`: nodes from the `dex_tensors` engine, each wired to the
nodes it takes as constructor inputs. Training drives the whole program in Isaac Lab. Deployment
builds only the nodes each robot process needs from the same declaration, so
the code that computes an observation in training is the code that computes it
on the robot side.

```{figure} /assets/diagrams/program-to-deployment.svg
:alt: One task program feeds two builds. Training runs every node, privileged ones included, inside Isaac Lab. Deployment builds the deployable nodes for each robot process from the plan the training run recorded.
:figclass: dex-diagram

One declaration, two builds: training and each deployed process.
```

[Understand the architecture](architecture.md) ·
[Zero-code deployment](tutorial-deploy.md) ·
[Look up a command](reference.md)

```{raw} html
<aside class="dex-contribute" aria-label="Project resources">
  <div><span class="dex-eyebrow">BUILD WITH DEX</span><h2>Make the next task yours.</h2><p>Read the implementation, try a tutorial and bring back a reproducible issue or improvement.</p></div>
  <div class="dex-actions"><a class="dex-button dex-button-primary" href="../../">Explore the repository ↗</a><a class="dex-button dex-button-quiet" href="tutorials/">Open the tutorials ↗</a><a class="dex-button dex-button-quiet" href="https://research.nvidia.com/labs/dex-robotics/">Meet the team and follow our research ↗</a></div>
</aside>
```

Source links point to the released repository. The recordings are bundled with
this documentation.

```{toctree}
:hidden:
:caption: Get started

installation
quickstart
```

```{toctree}
:hidden:
:caption: "Tutorials: train with a shipped recipe"

tutorials
tutorial-recipe
tutorial-evaluate
tutorial-scale
tutorial-dexscale
tutorial-chain
tutorial-deploy
```

```{toctree}
:hidden:
:caption: "Tutorials: make it your own"

tutorial-backends
tutorial-task
tutorial-robot
tutorial-sensor
```

```{toctree}
:hidden:
:caption: "Tutorials: methods from the papers"

tutorial-adept
tutorial-fovidex
```

```{toctree}
:hidden:
:caption: Concepts and how-to

architecture
configuration
```

```{toctree}
:hidden:
:caption: Reference

cheat-sheet
reference
reference-recipes
reference-training
reference-evaluation
reference-cluster
reference-assets
reference-physics
```
