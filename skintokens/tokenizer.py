import numpy as np
import torch

NUM_DISCRETE = 256
BRANCH = 256
BOS = 257
EOS = 258
SPRING = 260
PARTS = (261, 262)
CLS_NONE = 263
STYLES = {"rignet": 264, "vroid": 265, "articulation": 266}  # skeleton style (training set) class tokens
CLS = tuple(STYLES.values())
VOCAB_SIZE = 267

# grammar states of the skeleton sequence, then the skin token phase
S_BOS, S_CLS_PART_JOINT, S_PART_JOINT, S_JOINT2, S_JOINT3, S_BRANCH_PART_JOINT, S_JOINT, S_SKIN, S_END = range(9)


def state_masks(eos, device):
    """Additive logit mask per grammar state, [9, vocab]; eos is the model's end token, the last vocabulary entry."""
    vocab = eos + 1
    allowed = [[] for _ in range(9)]
    joints = list(range(NUM_DISCRETE))
    parts = [SPRING, *PARTS]
    allowed[S_BOS] = [BOS]
    allowed[S_CLS_PART_JOINT] = [CLS_NONE, *CLS, *parts, *joints]
    allowed[S_PART_JOINT] = parts + joints + [EOS]
    allowed[S_JOINT2] = allowed[S_JOINT3] = allowed[S_JOINT] = joints
    allowed[S_BRANCH_PART_JOINT] = joints + parts + [BRANCH, EOS]
    allowed[S_SKIN] = list(range(EOS, eos))
    allowed[S_END] = [eos]
    mask = torch.full((9, vocab), float("-inf"), device=device)
    for s, ids in enumerate(allowed):
        mask[s, ids] = 0.0
    return mask


class Grammar:
    """Incremental form of the upstream next_posible_token / bones_in_sequence automata and the vocabulary switch to skin tokens."""

    def __init__(self, tokens_per_skin):
        self.tokens_per_skin = tokens_per_skin
        self.state = S_BOS
        self.is_branch = False
        self.bones = 0
        self.skin = 0

    def copy(self):
        g = Grammar.__new__(Grammar)
        g.tokens_per_skin, g.state, g.is_branch, g.bones, g.skin = self.tokens_per_skin, self.state, self.is_branch, self.bones, self.skin
        return g

    def push(self, token):
        s = self.state
        if s == S_SKIN:
            self.skin += 1
            if 1 + self.skin == self.bones * self.tokens_per_skin:
                self.state = S_END
            return
        if token == EOS and s != S_BOS:
            self.state = S_SKIN
            return
        if s == S_BOS:
            self.state = S_CLS_PART_JOINT
        elif s == S_CLS_PART_JOINT:
            if token < NUM_DISCRETE:
                self.state = S_JOINT2
            elif token == CLS_NONE or token in CLS:
                self.state = S_PART_JOINT
            else:
                self.state = S_JOINT
        elif s == S_PART_JOINT:
            self.state = S_JOINT2 if token < NUM_DISCRETE else S_PART_JOINT
        elif s == S_JOINT2:
            self.state = S_JOINT3
        elif s == S_JOINT3:
            if not self.is_branch:
                self.bones += 1
            self.is_branch = False
            self.state = S_BRANCH_PART_JOINT
        elif s == S_BRANCH_PART_JOINT:
            if token == BRANCH:
                self.state = S_JOINT
                self.is_branch = True
            elif token < NUM_DISCRETE:
                self.state = S_JOINT2
            else:
                self.state = S_JOINT
        elif s == S_JOINT:
            self.state = S_JOINT2


def discretize(t):
    return np.clip(((t + 1.0) / 2.0 * NUM_DISCRETE).round(), 0, NUM_DISCRETE - 1).astype(np.int64)


def undiscretize(t):
    return (np.asarray(t).astype(np.float32) + 0.5) / NUM_DISCRETE * 2.0 - 1.0


def tokenize(joints, parents, style):
    """Skeleton tokens for joints [J, 3] in [-1, 1] ordered so every parent precedes its children, with a STYLES class token."""
    p = list(parents)
    p[0] = 0
    bones = discretize(np.concatenate([joints[p], joints], axis=1))
    tokens = [BOS, STYLES[style]]
    for i in range(len(joints)):
        if i > 0 and parents[i] != i - 1:
            tokens += [BRANCH, *bones[i]]
        else:
            tokens += list(bones[i, 3:])
    tokens.append(EOS)
    return [int(t) for t in tokens]


def detokenize(ids):
    """Joints [J, 3] and parents of a skeleton token sequence that starts with BOS and ends with EOS."""
    ids = np.asarray(ids)
    if ids[0] != BOS or ids[-1] != EOS:
        raise ValueError("SkinTokens produced a malformed skeleton sequence.")
    ids = ids[1:-1]
    joints, p_joints = [], []
    i = 0
    is_branch = False
    last = None
    while i < len(ids):
        t = ids[i]
        if t < NUM_DISCRETE:
            if is_branch:
                p_joints.append(undiscretize(ids[i:i + 3]))
                current = undiscretize(ids[i + 3:i + 6])
                i += 6
            else:
                current = undiscretize(ids[i:i + 3])
                p_joints.append(current if not joints else last)
                i += 3
            joints.append(current)
            last = current
            is_branch = False
        elif t == BRANCH:
            is_branch = True
            last = None
            i += 1
        elif t == SPRING or t in PARTS or t in CLS or t == CLS_NONE:
            i += 1
        else:
            raise ValueError(f"SkinTokens produced an unexpected skeleton token {t}.")
    if not joints:
        raise ValueError("SkinTokens produced an empty skeleton.")
    joints = np.stack(joints)
    parents = [-1]
    for k in range(1, len(joints)):
        best, pid = 999999, None
        for j in reversed(range(k)):
            d = ((joints[j] - p_joints[k]) ** 2).sum()
            if d < best:
                best, pid = d, j
        parents.append(pid)
    return joints, parents
