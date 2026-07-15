"""
Knowledge Graph Retrieval: multi-hop traversal with conditional filtering.

Run: python illustrations/09_knowledge_graph_traversal.py
"""

import networkx as nx


def run():
    # Triples as if extracted from indexed chunks by an LLM/NER pass at
    # ingestion time. Extraction, not traversal, is the expensive step in
    # a real deployment of this technique.
    triples = [
        ("Project Atlas", "has-supplier", "VendorCorp Industries"),
        ("Project Atlas", "has-supplier", "Nexline Components"),
        ("VendorCorp Industries", "subject-to", "ECCN 3A001"),
        ("ECCN 3A001", "status", "active"),
        ("Nexline Components", "subject-to", "ECCN 7A994"),
        ("ECCN 7A994", "status", "expired"),
    ]

    graph = nx.MultiDiGraph()
    for h, r, t in triples:
        graph.add_edge(h, t, relation=r)

    def two_hop_active_restrictions(graph, project):
        answers = []
        for _, supplier, d1 in graph.out_edges(project, data=True):
            if d1["relation"] != "has-supplier":
                continue
            for _, restriction, d2 in graph.out_edges(supplier, data=True):
                if d2["relation"] != "subject-to":
                    continue
                for _, status_val, d3 in graph.out_edges(restriction, data=True):
                    if d3["relation"] == "status" and status_val == "active":
                        answers.append((supplier, restriction))
        return answers

    query = "Which vendors supplying Project Atlas have active export restrictions?"
    print(f"Query: {query}\n")

    results = two_hop_active_restrictions(graph, "Project Atlas")
    print("Vendors supplying Project Atlas with active export restrictions:")
    for supplier, restriction in results:
        print(f"  {supplier} (restricted under {restriction})")

    print(
        "\nNexline Components is correctly excluded: it does supply Project "
        "Atlas and is subject to an ECCN, but that classification's status "
        "is 'expired', not 'active'. A similarity score has no way to "
        "encode a conditional, multi-hop exclusion like this -- both dense "
        "and sparse retrieval would score chunks about Nexline as at least "
        "plausibly relevant to this query."
    )
    return results


if __name__ == "__main__":
    run()
