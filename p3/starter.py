def evaluate(nodes, inputs, target):
    raise NotImplementedError


def gradients(nodes, inputs, target):
    raise NotImplementedError


def profile(nodes, inputs, target, limit, policy):
    raise NotImplementedError


def chain_gpu(x, weights, policy):
    raise NotImplementedError
