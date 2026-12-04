"""bicycle_kick mdp — core's task-blind terms plus the ones that mention a ball or a goal.

`from orcs.core.mdp import *` first, so `mdp.<name>` resolves mjlab's stock
library, orcs's robot/clip/entity terms, and bicycle_kick's own from one namespace.
No `events.py`: the serve rides the motion timeline (`commands.BicycleKickCommand`), and
both resets it needs are the command's RSI.
"""

from orcs.core.mdp import *  # noqa: F401, F403
from orcs.tasks.bicycle_kick.mdp.commands import *  # noqa: F403
from orcs.tasks.bicycle_kick.mdp.observations import *  # noqa: F403
from orcs.tasks.bicycle_kick.mdp.rewards import *  # noqa: F403
