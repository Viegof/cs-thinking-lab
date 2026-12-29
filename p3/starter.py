"""Reference implementation of scalar computation graphs and a tensor chain."""


def _order(nodes, inputs, target):
    order = []
    state = {}
    stack = [(target, False)]
    while stack:
        name, closing = stack.pop()
        if name in inputs:
            continue
        if name not in nodes:
            raise ValueError(f'missing name {name!r}')
        if closing:
            state[name] = 2
            order.append(name)
            continue
        if state.get(name) == 1:
            raise ValueError(f'cycle involving {name!r}')
        if state.get(name) == 2:
            continue
        operation = nodes[name]
        if len(operation) != 3 or operation[0] not in ('add', 'mul'):
            raise ValueError(f'invalid operation at {name!r}')
        state[name] = 1
        stack.append((name, True))
        stack.append((operation[2], False))
        stack.append((operation[1], False))
    return order


def _apply(op, a, b):
    return a+b if op == 'add' else a*b


def _values(nodes, inputs, order):
    values = dict(inputs)
    for name in order:
        op, a, b = nodes[name]
        values[name] = _apply(op, values[a], values[b])
    return values


def evaluate(nodes, inputs, target):
    order = _order(nodes, inputs, target)
    return _values(nodes, inputs, order)[target]


def _backward(nodes, inputs, target, order, get_values):
    grads = {target: 1.0}
    for name in reversed(order):
        op, a, b = nodes[name]
        g = grads.get(name, 0.0)
        if op == 'add':
            ga = gb = g
        else:
            va, vb = get_values(a, b)
            ga, gb = g*vb, g*va
        grads[a] = grads.get(a, 0.0) + ga
        grads[b] = grads.get(b, 0.0) + gb
    return {name: grads.get(name, 0.0) for name in inputs}


def gradients(nodes, inputs, target):
    order = _order(nodes, inputs, target)
    values = _values(nodes, inputs, order)
    return _backward(nodes, inputs, target, order, lambda a, b: (values[a], values[b]))


def profile(nodes, inputs, target, limit, policy):
    order = _order(nodes, inputs, target)
    if policy == 'all':
        if policy == 'all' and limit is not None:
            raise ValueError('all requires limit=None')
        peak = max(0, len(order)-1)
        if limit is not None and peak > limit:
            raise ValueError('keep exceeds slot limit')
        values = _values(nodes, inputs, order)
        return _backward(nodes, inputs, target, order, lambda a,b: (values[a], values[b])), peak, len(order)
    if policy not in ('keep','recompute') or limit is None or limit < 0:
        raise ValueError('recompute requires nonnegative limit')
    peak = 0
    count = 0
    cache = {}
    # Pin evenly spaced results only after the initial sweep.
    slots = min(len(order)//2, limit//3) if policy == 'keep' else 0
    selected = {order[(i+1)*len(order)//(slots+1)-1] for i in range(slots)}
    def compute(name, held=0):
        nonlocal peak, count
        if name in inputs:
            return inputs[name]
        if name in cache:
            return cache[name]
        held += len(cache)
        suborder = _order(nodes, inputs | cache, name)
        uses = {node: 0 for node in suborder}
        for node in suborder:
            _, a, b = nodes[node]
            if a in uses:
                uses[a] += 1
            if b in uses:
                uses[b] += 1
        values = {}
        resident = 0
        def value(key):
            return inputs[key] if key in inputs else cache[key] if key in cache else values[key]
        for node in suborder:
            op, a, b = nodes[node]
            values[node] = _apply(op, value(a), value(b))
            count += 1
            if node != target:
                resident += 1
            peak = max(peak, held + resident)
            if peak > limit:
                raise ValueError(f'recompute exceeds slot limit at {node!r}')
            if name == target and node in selected:
                cache[node] = values[node]
            for dependency in (a, b):
                if dependency in uses:
                    uses[dependency] -= 1
                    if uses[dependency] == 0:
                        del values[dependency]
                        if dependency != target and dependency not in cache:
                            resident -= 1
        return values[name]
    compute(target)
    def get_values(a, b):
        left = compute(a)
        if a == b:
            return left, left
        held = int(a in nodes and a != target and a not in cache)
        return left, compute(b, held=held)
    return _backward(nodes, inputs, target, order, get_values), peak, count


def chain_gpu(x, weights, policy):
    import torch
    if policy not in ('all', 'limited'):
        raise ValueError('unknown policy')
    with torch.no_grad():
        value = x
        activations = [x] if policy == 'all' else None
        for weight in weights:
            value = torch.tanh(value @ weight)
            if activations is not None:
                activations.append(value)
        objective = value.mean()
        upstream = torch.ones_like(value) / value.numel()
        dw = torch.empty_like(weights)
        for i in range(len(weights)-1, -1, -1):
            if activations is None:
                before = x
                for j in range(i):
                    before = torch.tanh(before @ weights[j])
                after = torch.tanh(before @ weights[i])
            else:
                before, after = activations[i], activations[i+1]
            local = upstream * (1 - after.square())
            dw[i] = before.T @ local
            upstream = local @ weights[i].T
        return objective, upstream, dw
