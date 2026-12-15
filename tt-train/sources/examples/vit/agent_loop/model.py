from steps import add, attention, gelu, layernorm, linear, pool, rho, tanh


def block(Z, p):  # (6)
    QKV = linear("qkv", layernorm("ln1", Z, p.ln1), p.qkv)  # [Q K V] = LN1(Z) W_qkv + b_qkv
    O = attention("attn", QKV)  # O = Att(Q, K, V)
    Z = add("add1", Z, linear("out", O, p.out))  # Z' = Z + O W_o + b_o
    U = gelu("gelu", linear("fc1", layernorm("ln2", Z, p.ln2), p.fc1))  # U = GELU(LN2(Z') W_1 + b_1)
    return add("add2", Z, linear("fc2", U, p.fc2))  # Z_l = Z' + U W_2 + b_2


def h(x, theta):
    Z = add("pos", linear("embed", rho("rho", x), theta.embed), theta.T)  # (5)
    for p in theta.blocks:  # 12 blocks
        Z = block(Z, p)
    f = pool("pool", layernorm("ln", Z, theta.ln))  # (7), first line
    return linear("cls", tanh("tanh", linear("pre", f, theta.pre)), theta.cls)  # (7), second line
