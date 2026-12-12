"""Summarize repeated verified transitions without duplicating evidence."""
def consolidate(graph, minimum=3):
    rows = graph.db.execute("""
        SELECT s.label,a.label,d.label,e.count FROM edge e
        JOIN symbol s ON e.src=s.id JOIN symbol a ON e.action=a.id
        JOIN symbol d ON e.dst=d.id WHERE e.count>=?
        ORDER BY e.count DESC, e.src,e.action,e.dst
    """, (minimum,))
    return [{"state":s,"action":a,"outcome":d,"support":count,
             "confidence":graph.assess(s,a,d)["probability"]} for s,a,d,count in rows]
