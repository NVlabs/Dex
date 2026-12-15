"""Resolve a training run on W&B and its local download cache, without opening a run."""

import os
import re

import wandb


class WandbApiHandler:
    """Resolves one W&B run for reading its files; doesn't require wandb.init()."""

    def __init__(self, run_path: str) -> None:
        api = wandb.Api()
        tag, _, path = run_path.partition(":")
        if tag == "id":
            self.run = api.run(path)
        elif tag == "name":
            entity, project, name_prefix = path.split("/")
            path_prefix = f"{entity}/{project}"
            runs_info = api.runs(
                path_prefix,
                filters={
                    "display_name": {"$regex": f"^{re.escape(name_prefix)}"},
                },
            )
            if len(runs_info) == 0:
                raise ValueError(f"not found: {run_path=}")
            # The prefix also matches runs whose names extend the requested
            # one (a derived run published as ``<source>-<suffix>``); the
            # exactly named run is the one asked for.
            exact = [r for r in runs_info if r.name == name_prefix]
            if len(exact) == 1:
                match = exact[0]
            elif len(runs_info) == 1:
                match = runs_info[0]
            else:
                names = "; ".join(f"{i}) {r.name}" for i, r in enumerate(runs_info))
                raise ValueError(f"too many found: {run_path=}: {names}")
            self.run = api.run(f"{path_prefix}/{match.id}")
        else:
            raise ValueError(f"{run_path=} must start with 'id:' or 'name:'")

        self.save_dir = f"wandb_downloads/{self.run.id}"
        if os.path.islink(self.save_dir):
            raise ValueError(
                f"{self.save_dir} is another run's name link, not run {self.run.id}'s cache: "
                f"a run is named {self.run.id!r}. Remove the link and resolve again."
            )

        # Cache run metadata for local discoverability
        os.makedirs(self.save_dir, exist_ok=True)
        name_file = os.path.join(self.save_dir, ".run_name")
        with open(name_file, "w") as f:
            f.write(self.run.name)

        # A name → id symlink, through which resolve_from_cache finds the cache by run
        # name. Only a name that is one path component gets one, so the link stays in
        # wandb_downloads/; "", "." and ".." pass that check but name wandb_downloads/
        # itself or its parent, a directory no symlink can replace. A link the
        # filesystem cannot make (those, a name too long or holding a NUL, no symlinks,
        # another process first) is left out: resolution by name then goes to W&B.
        name = self.run.name
        name_link = os.path.join("wandb_downloads", name)
        if os.path.basename(name) == name and not os.path.lexists(name_link):
            try:
                os.symlink(self.run.id, name_link)
            except (OSError, ValueError):
                pass
