### Decentralized Population-Based Training on dex-rl

#### Overview

Applications of evolutionary algorithms to reinforcement learning have
been popularized by publications such as [Capture the Flag](https://www.science.org/doi/full/10.1126/science.aau6249) by DeepMind.
Diverse populations of agents trained simultaneously can more efficiently explore the space of behaviors compared
to an equivalent amount of compute thrown at a single agent.

Typically Population-Based Training (PBT) is utilized in the context of multi-agent learning and self-play.
Agents trained with PBT in multi-agent environments exhibit more robust behaviors and are less prone to overfitting
and can avoid collapse modes common in self-play training.
Recent results in environments such as [StarCraft II](https://www.nature.com/articles/s41586-019-1724-z.epdf?author_access_token=lZH3nqPYtWJXfDA10W0CNNRgN0jAjWel9jnR3ZoTv0PSZcPzJFGNAZhOlk4deBCKzKm70KfinloafEF1bCCXL6IIHHgKaDkaTkBcTEv7aT-wqDoG1VeO9-wO3GEoAMF9bAOt7mJ0RWQnRVMbyfgH9A%3D%3D)
show that PBT is instrumental in achieving human-level performance in these task.

Dextrah uses PBT with single-agent environments to solve hard manipulation problems
and find good sets of hyperparameters and hyperparameter schedules. The implementation is
`src/dextrah/training/pbt/population.py`: `PbtObserver` is the dex-rl training controller,
`_PbtStep` the selection at each boundary, `FilesystemPopulation` the shared workspace.

#### Algorithm

In PBT, instead of training a single agent we train a population of N agents.
Agents with a performance considerably worse than a population best are stopped, their policy weights are replaced
with those of better performing agents, and the training hyperparameters are changed
before training is resumed.

A typical implementation of PBT relies on a single central orchestrator that monitors the processes and restarts them
as needed (i.e. this is the approach used by Ray & RLLIB).
An alternative approach is decentralized PBT. It requires fewer moving parts and is robust to failure of any single component
(i.e. due to hardware issue). In decentralized PBT each process monitors its own standing with respect to the population,
restarts itself as needed, etc.

Dextrah implements decentralized PBT that relies on access to a shared part of filesystem available to all agents
(`pbt.workspace`; the cross-host locking it needs is below).

The algorithm proceeds as follows:
- every `pbt.interval_steps` environment steps (a generation boundary) each agent publishes a population snapshot: its
  checkpoint, its learning hyperparameters and its objective, the mean of `pbt.objective_key` over the latest
  `num_envs` episodes rank 0 completed
- after publishing, the agent compares its own performance to the other agents' newest snapshots no newer than its
  generation (i.e. agents don't compare themselves against versions of other agents that learned from more experience)
- no agent is replaced or mutated while the population's best objective is below `pbt.min_best_objective`
- if the agent is not in the bottom `pbt.replace_fraction` of the population, and its objective is not below a fifth of
  the best, it continues training without any changes
- otherwise it picks a donor at random from the top `pbt.replace_fraction` of the population (only donors at or above
  `pbt.min_best_objective`); if the donor is far enough ahead, its policy weights replace the agent's, else the agent
  keeps its own weights; either way its hyperparameters are mutated and the training process restarts from that
  checkpoint.

#### PBT parameters and settings

The `pbt:` block of the dex-rl agent yaml (`PbtConfig`; the Rizon-Sharpa reposing PBT yaml
`src/dextrah/envs/rizon_sharpa/cspace_reposing/agents/dex_rl_reposing_pbt_cfg.yaml` is the example) holds
these settings, each required:

- `enabled`, `backend` (`filesystem`) and the per-job identity `policy_idx`, `num_policies`, `population_id`,
  `workspace` (an absolute shared path): the identity is declared `???`, and the launcher's `--pbt` fan-out sets
  all of them (`num_policies` from the recipe).
- `objective_key` - the episode extra PBT ranks on (`true_objective` for the reposing tasks).
- `interval_steps` - how often do we perform the PBT check and compare ourselves against other agents.
Typical values are in 10^6-10^8 range. Larger values are recommended for harder tasks.
- `start_after` - start PBT checks after we trained for this many steps after experiment start or restart. Larger values allow
the population to accumulate some diversity.
- `replace_fraction` - fraction of the population to be replaced by better-performing agents, in (0, 0.5].
- `replace_threshold_frac_std` - minimal difference in performance of the agents that warrants the replacement
of policy weights with weights of a better-performing agent. Defined as a fraction of standard deviation of the population.
- `replace_threshold_frac_absolute` - minimal difference in performance of the agents that warrants the replacement
of policy weights defined as a fraction of the donor's objective. Both STD and ABSOLUTE thresholds should be exceeded if
weights are to be replaced.
- `mutation_rate` - probability that a particular hyperparameter is mutated; `change_min` / `change_max` bound the
factor `mutate_float` scales a value by.
- `min_best_objective` - no policy is replaced or mutation-restarted while the population's best objective is below this
value. Before any policy has learned the task the objective is noise (e.g. the accidental-success rate at ADR level 0), and
ranking on noise clones and restarts policies at random; the reward dip that precedes takeoff makes exactly the lineage about
to succeed look worst, so an ungated population can churn indefinitely without ever taking off. Set it just above the noise
floor of the task's objective (0.05 for the reposing tasks, whose objective at ADR 0 is the success rate). The same bar
also filters donors once the gate is open: the "best" group is sized by `replace_fraction`, so right after the first
takeoff it is one or two real leaders plus noise-level policies, and a noise-level donor always fails the objective-delta
check and degrades the round to a mutation-only restart. Only policies at or above the bar donate weights.
- `mutation` - the mutation scheme: which hyperparameters are mutated and how.

A population needs `num_policies >= 3`: selection needs at least three valid objectives.

#### Mutation

The mutation scheme maps dex-rl config paths to mutation functions:
```
pbt:
  mutation:
    algo_cfg.optimizer.lr: mutate_float
    algo_cfg.max_grad_norm: mutate_float
    algo_cfg.entropy_coef: mutate_float
    algo_cfg.clip_eps: mutate_eps_clip
    algo_cfg.num_epochs: mutate_mini_epochs
    algo_cfg.gamma: mutate_discount
```

The mutable paths are the ones `_SUPPORTED_MUTATION_PATHS` in `population.py` lists; another path is refused. The mutation
functions are defined in `src/dextrah/training/pbt/mutation.py`.

A typical float parameter mutation function is trivial:

```
def mutate_float(x, change_min=1.1, change_max=1.5):
    perturb_amount = random.uniform(change_min, change_max)
    new_value = x / perturb_amount if random.random() < 0.5 else x * perturb_amount
    return new_value
```

Some special parameters such as the discount factor require special mutation rules.

#### Target objective

In order to function, PBT needs a measure of _performance_ for individual agents: the episode extra
`pbt.objective_key` names, one value per completed episode. The environment adds it to the extras it returns;
the reposing family reports `true_objective`.
PBT ranks on this objective, not on the reward.

#### Running PBT experiments

The shared recipe CLI is `dextrah.training.launch`. `--pbt` submits one job per policy (the population size is the
recipe's `pbt.num_policies`) and appends each job's identity: `pbt.enabled=true`, `pbt.backend=filesystem`,
`pbt.num_policies`, `pbt.policy_idx`, `pbt.population_id` (the workflow name), `pbt.workspace=<pbt_root>/pbt_shared`
and `--experiment_name=<workflow name>-policy_<i>`. Structural `pbt.*` overrides after `--` are rejected: edit the
recipe instead.

```bash
python -m dextrah.training.launch --profile configs/local/osmo.toml --pool <pool> \
    --num_gpus 8 --memory 900Gi --workflow_name rs_reposing_dex_rl_pbt16 \
    --recipe_yaml configs/train/cspace_reposing/rizon_sharpa_reposing_pretrain_pbt.yaml \
    --pbt --pbt_root <shared mount>/$USER/workspace_dextrah_pbt/<sweep> \
    -- --wandb_project=<project>
```

A lost policy is resubmitted with the same command plus `--pbt_policy_idx <i>`, from the population's commit and
with `--dep_commit NAME=COMMIT` for every `deps.toml` repo that tracks a branch, at the commit the population cloned
(its submission summary and every policy's `workspace-snapshot.yaml` list them). The snapshot is part of PBT's
compatibility fingerprint, so a replacement that cloned other code would be refused; the launcher requires the
commits. A nonnegative recipe or trailing
`--seed` is the population base: policy `i` uses `base + i * num_gpus`, and dex-rl adds its rank. A local run passes
the identity as trailing overrides itself. The other reposing PBT recipes, Newton included,
launch the same way ([cluster runs](../../../../docs/manual/reference-cluster.md)).

Dextrah's durable restart
supervisor and request/checkpoint validation live in
`dextrah.training.pbt.restart_supervisor`, which uses only the standard library
and PyYAML. Its version-1 shared-workspace state and restart-request formats
are unchanged by this module separation; existing population workspaces can
resume without migration.

A local dex-rl command with an explicit `pbt.enabled=false` or numeric zero
(including `0.0` and `0e3`) bypasses restart supervision even if population
identity arguments remain on the command line. It neither reads nor modifies
that population's workspace, and an existing completion marker does not prevent
ordinary training from starting. The final override wins; supported booleans and
finite numbers use dex-rl's numeric-first coercion. Empty/null values, strings,
containers, and nonfinite numbers raise a `RecipeError` naming the override before
workspace access. Multi-node validation uses the same final override: an explicit
dex-rl opt-out permits ordinary multi-node training with retained identity
arguments. Enabled PBT still requires one node per policy.

The dex-rl agent leaves `pbt.num_policies` unresolved alongside its population
identity fields. The recipe supplies the population size for both submission
fan-out and training. A direct agent launch must supply it explicitly.

The PBT shared workspace requires coherent cross-host `flock` semantics.
The supervisor and worker locks are the ownership guards for each policy;
mounts with disabled or host-local advisory locks are unsupported. See the
[cluster runs](../../../../docs/manual/reference-cluster.md) for mount requirements
and a two-node verification procedure before choosing `--pbt_root`.
Recovery acquires the worker's `owner.lock` while holding `supervisor.lock` before
reconciling state or pruning pins. If a child outlives its launcher, a replacement
launcher refuses recovery until that worker exits. The ownership lock is released
before launching the next child.

On worker startup, the population store acquires `owner.lock` and reconciles
population models against every numeric YAML commit marker. It removes only
unreferenced canonical population model files and their `_meta.pkl` sidecars in
that policy's directory, so interrupted publication or retention cannot
accumulate orphaned checkpoints. A published dex-rl snapshot carries the
`CheckpointMetadata` sidecar `scripts/rl/train.py` writes at every save,
committed before its model, and the best archive links it beside the archived model.
A snapshot published before snapshots carried the sidecar is archived with its model
and metadata alone, and one printed line names it: that archive can neither be
distilled from nor deployed. Each policy's best archive keeps its three latest
archives whole, however many files each holds.
Committed models, restart/recovery pins, checkpoint-manager state, and other
policies' files retain their existing lifetimes. Invalid snapshot metadata
aborts reconciliation before any population model is deleted.

Supervised PBT reconciles shared boundary and periodic recovery checkpoints
at launcher startup and after every retriable child crash. Within the current
restart serial, a newer local checkpoint wins by completed-update count; shared
state wins ties so acknowledged generations are retained. A newer restart serial
takes precedence over checkpoints from before that exploit. Local candidates must
have been saved after the latest exploit or shared recovery. Their recorded
`configs/dex_rl_exp.yaml` must identify the same enabled PBT population, workspace,
policy, and restart serial. Unidentified or foreign runs are excluded before
checkpoint selection; an explicit `--log_dir_root` also scopes discovery.
The supervisor pins and commits selected shared state before relaunch, preserving
mutations and W&B identity; ordinary crash recovery still consumes the configured
retry budget. An accepted dex-rl exploit starts a new lineage with a fresh crash
budget; shared crash recovery does not reset that budget. Checkpoint and
supervisor schemas are unchanged.

Dex-rl PBT passes the recipient's persisted W&B identity through the existing
`--wandb_run_id` CLI flag on child launches, including retries before a first
checkpoint and recovery by a new supervisor. Restart requests retain their
`wandb_run_id` field; generic dex-rl logging reads no PBT environment variable.
When the recipient identity is available, each relaunched child receives exactly
one `--wandb_run_id`, replacing earlier paired or equals-form flags.
Supervised PBT rejects `--wandb_run_name`
before the first child or workspace access: the persisted ID also determines
the name on relaunch. Ordinary dex-rl name handling is unchanged.

The launcher requires a completion sentinel from every expected rank only for
supervised PBT workers. Each rank writes `<prefix>.<rank>` after its main
function returns successfully, before simulation-runtime teardown (Kit fast
shutdown may terminate the process there). The launcher also requires a zero
process exit status, so teardown failures still fail. The launcher
clears these files before each child launch and accepts exit zero only when
every rank completed. One successful rank
cannot hide another rank's swallowed crash. The launcher and training entrypoint
share the launcher's `COMPLETED_FILE_ENV` constant; durable workspace formats
are unchanged.
Ordinary dex-rl runs retain exit-code-based completion.

Ctrl-C/SIGINT cancels the launcher with status 130. A child killed by SIGINT
or exiting with 130 does not consume a queued restart request or trigger a
crash retry; a launcher-side `KeyboardInterrupt` propagates. A pending durable
dex-rl request and its donor pin remain available for an explicit later launch
of that policy.

All required dex-rl `pbt.*` values reject unfilled `???` markers at startup,
including local-run population identity, policy index, and workspace.

`PbtObserver` implements dex-rl's `TrainingController`. The entrypoint
passes it as `training_controller`; `after_rollout(RolloutInfo)` receives an
immutable snapshot of the completed-update count, training environment steps,
terminal episode count, and terminal episode extras. Extras are a read-only
mapping of tuples. The snapshot exposes no live learner or collector; the host
controller owns the resources it needs. It returns `ControlResult` containing
its metrics and an explicit `StopAction`.

Dex-rl PBT boundary readiness is decided on rank zero and broadcast on every
rollout callback before branching. All ranks enter or skip the boundary
collectives together even when their startup timers differ. The companion
dex-rl `TrainingControlDriver` coordinates the result across ranks. A committed
restart returns `STOP_WITHOUT_SAVE`; other updates return `CONTINUE`. All ranks
finish the current learner update and logging, then a restart skips periodic
and final checkpoint saves. The replacement child restores the pinned donor;
the callback does not replace the live learner. Known native budget/score
completion skips the callback and performs normal checkpoint completion.
PBT rejects evaluation plateau early stopping because its boundary snapshots
do not preserve that history; ordinary periodic evaluation is supported.

Checkpoint-selection persistence is a separate, optional dex-rl contract.
Dextrah explicitly passes the same host object as `checkpoint_selection_store`,
using its `load()` and `persist(state)` methods. This keeps the recipient's
best-score, EMA, and periodic-save history outside donor checkpoints in
`checkpoint_manager_state.pth`. Rank zero persists selection history with actual
best, periodic or final saves. Reward and EMA changes do not trigger their own
writes; after restart, EMA resumes from the latest saved selection snapshot.
Peers may collect the next rollout during checkpoint I/O, then agree its result
before another controller/learner update. Other controller lifecycle
hooks have defaults; Dextrah implements the hooks needed for ADR and PBT restore.

Use matching launcher and companion dex-rl revisions: the former
`training_observer` keyword and mutable callback arguments are replaced by
`training_controller`, immutable snapshots, and explicit results. Generic
`all_gather_object` preserves values by rank without changing their types.
This API update changes no version-1 workspace, restart-request, or checkpoint
selection payloads, W&B identity fields, deployment artifacts, or SHM layout.
Existing populations still require their compatible recorded configuration
and fingerprint; the API update does not migrate experiment configurations.
