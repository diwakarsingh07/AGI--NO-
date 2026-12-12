"""Persist checked grounded derivations with provenance."""
def link(graph, rule, premises, conclusion, source):
    axiom = graph.node("axiom", rule, source)
    inputs = [axiom] + list(premises)
    output = graph.node("conclusion", conclusion, source)
    with graph.db:
        graph.db.execute("BEGIN IMMEDIATE")
        for _, bid in graph.options(output):
            saved = {row[0] for row in graph.db.execute(
                "SELECT node FROM ax_input WHERE bridge=? AND role='premise'", (bid,))}
            if saved == set(inputs):
                break
        else:
            bid = graph.bridge("DERIVES_FROM", inputs, [], output, source)
    return axiom, bid, output
