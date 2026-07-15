"""
BM25 and Lexical Retrieval: exact term matching.

Run: python illustrations/07_bm25_exact_match.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from lexical_retriever import BM25Index


def run():
    corpus = {
        "chunk_A": (
            "In October 2023, security researchers disclosed a novel "
            "denial-of-service technique targeting the HTTP/2 protocol. "
            "The issue, tracked as CVE-2023-44487 and commonly referred to "
            "as the 'HTTP/2 Rapid Reset' attack, exploits the ability of a "
            "client to rapidly open and cancel streams within a single "
            "connection. Because many server implementations process the "
            "stream creation before fully accounting for the cancellation, "
            "an attacker can generate a large number of requests with "
            "minimal client-side resource cost, overwhelming backend "
            "request-handling logic. The vulnerability affected major web "
            "server software, load balancers, and cloud providers, "
            "including implementations of nginx, Apache Tomcat, and "
            "several gRPC libraries. Mitigations included stricter limits "
            "on concurrent stream resets per connection and rate-limiting "
            "at the connection level. Because the underlying weakness is "
            "protocol-level rather than implementation-specific, patching "
            "required coordinated updates across a wide range of vendors "
            "throughout late 2023."
        ),

        "chunk_B": (
            "A separate advisory published around the same period, "
            "CVE-2023-44488, concerns an unrelated memory-safety defect in "
            "a legacy TLS library still bundled with some embedded network "
            "appliances. The flaw is a heap-based buffer overflow "
            "triggered during the parsing of malformed X.509 certificate "
            "extensions, and can be reached remotely by any peer able to "
            "present a certificate during the TLS handshake. Successful "
            "exploitation could allow an attacker to corrupt adjacent heap "
            "memory and, depending on the allocator and platform, "
            "potentially achieve remote code execution. Unlike protocol-"
            "level flaws that require coordinated multi-vendor mitigation, "
            "this issue is confined to a single codebase and is resolved "
            "by upgrading to a patched release of the library. Several "
            "downstream distributions had not yet shipped the fix at the "
            "time of public disclosure, leaving a window of exposure for "
            "devices that do not receive frequent firmware updates."
        ),

        "chunk_C": (
            "Rapid reset style attacks are a broader class of resource-"
            "exhaustion techniques that predate the specific HTTP/2 "
            "disclosure and are not tied to any single CVE identifier. "
            "The general pattern involves a client opening a stream or "
            "session and immediately cancelling it before the server has "
            "finished allocating or logging state for that request, "
            "forcing the server to repeatedly perform setup work that is "
            "discarded before it can be reused or billed against a rate "
            "limit. This pattern has appeared in various forms across "
            "multiple protocols beyond HTTP/2, including some "
            "implementations of QUIC and certain RPC frameworks that "
            "support multiplexed streams over a single connection. "
            "Defensive measures generally focus on accounting for stream "
            "creation cost eagerly, before cancellation can be processed, "
            "rather than lazily at the point of full request completion."
        ),

        "chunk_D": (
            "Cloud providers responded to the HTTP/2 rapid reset "
            "disclosures with a mix of infrastructure-level mitigations "
            "and customer-facing guidance published in the weeks "
            "following the coordinated disclosure. Recommendations "
            "typically included enabling connection-level reset "
            "thresholds, monitoring for anomalous spikes in stream churn, "
            "and applying vendor patches as they became available across "
            "reverse proxies, API gateways, and origin servers. Several "
            "providers noted that the underlying protocol weakness had "
            "been present in the HTTP/2 specification since its adoption "
            "and that the October 2023 disclosures represented the first "
            "large-scale, coordinated exploitation of the pattern in the "
            "wild, rather than the discovery of a new implementation bug "
            "in any single product."
        ),
    }

    index = BM25Index.build(chunk_ids=list(corpus.keys()), texts=list(corpus.values()))

    query = "CVE-2023-44487"
    results = index.query(query, top_k=4)

    print(f"BM25 scores for query {query!r}:")
    for r in results:
        print(f"  {r['chunk_id']}: {r['sparse_score']:.3f}")

    return results


if __name__ == "__main__":
    run()