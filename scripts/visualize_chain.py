"""
Evidence Chain Visualization
==============================
Generates an interactive HTML visualization of evidence chains.

Shows: Claim → Evidence₁ → Evidence₂ → … → Verdict
Each node is colored by its role and sized by score.

Usage:
    python scripts/visualize_chain.py
    python scripts/visualize_chain.py --claim "Einstein won Nobel Prize for relativity"
    python scripts/visualize_chain.py --output my_chain.html
"""

import sys
import argparse
from pathlib import Path

project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

import plotly.graph_objects as go
import networkx as nx


def create_chain_graph(claim: str, evidence_chain: list, verdict: str, confidence: float):
    """
    Build a NetworkX graph from an evidence chain.
    
    Args:
        claim: The original claim text
        evidence_chain: List of evidence dicts with 'hop', 'text', 'score', 'doc_id'
        verdict: SUPPORTS / REFUTES / NOT ENOUGH INFO
        confidence: Confidence score (0-1)
    
    Returns:
        NetworkX DiGraph
    """
    G = nx.DiGraph()
    
    # Add claim node
    G.add_node("claim", label=claim[:80] + ("..." if len(claim) > 80 else ""),
               full_text=claim, node_type="claim", score=1.0)
    
    # Add evidence nodes
    prev_node = "claim"
    for i, ev in enumerate(evidence_chain):
        node_id = f"evidence_{i+1}"
        text = ev.get("text", "")
        G.add_node(node_id,
                   label=text[:60] + ("..." if len(text) > 60 else ""),
                   full_text=text,
                   node_type="evidence",
                   score=ev.get("score", 0),
                   hop=ev.get("hop", i+1),
                   doc_id=ev.get("doc_id", "?"),
                   query=ev.get("query_used", ""))
        G.add_edge(prev_node, node_id, weight=ev.get("score", 0))
        prev_node = node_id
    
    # Add verdict node
    G.add_node("verdict",
               label=f"{verdict}\n({confidence:.0%})",
               full_text=f"{verdict} with {confidence:.1%} confidence",
               node_type="verdict",
               score=confidence)
    G.add_edge(prev_node, "verdict", weight=confidence)
    
    return G


def visualize_chain(G, output_path: str = "evidence_chain.html"):
    """
    Create an interactive Plotly visualization of the evidence chain graph.
    """
    # Use a hierarchical layout (top to bottom)
    pos = {}
    nodes = list(G.nodes())
    n = len(nodes)
    for i, node in enumerate(nodes):
        pos[node] = (0, -(i * 2))  # Vertical layout
    
    # Color map
    color_map = {
        "claim": "#06b6d4",     # Cyan
        "evidence": "#3b82f6",  # Blue
        "verdict": "#8b5cf6",   # Purple
    }
    
    verdict_text = G.nodes["verdict"]["label"] if "verdict" in G.nodes else ""
    if "SUPPORTS" in verdict_text:
        color_map["verdict"] = "#10b981"  # Green
    elif "REFUTES" in verdict_text:
        color_map["verdict"] = "#ef4444"  # Red
    else:
        color_map["verdict"] = "#f59e0b"  # Amber
    
    # Create edge traces
    edge_x, edge_y = [], []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
    
    edge_trace = go.Scatter(
        x=edge_x, y=edge_y,
        line=dict(width=2, color="rgba(148, 163, 184, 0.5)"),
        hoverinfo="none",
        mode="lines"
    )
    
    # Create arrow annotations
    annotations = []
    for u, v in G.edges():
        x0, y0 = pos[u]
        x1, y1 = pos[v]
        weight = G.edges[u, v].get("weight", 0)
        annotations.append(dict(
            ax=x0, ay=y0,
            x=x1, y=y1,
            xref="x", yref="y",
            axref="x", ayref="y",
            showarrow=True,
            arrowhead=3,
            arrowsize=1.5,
            arrowwidth=2,
            arrowcolor="rgba(148, 163, 184, 0.6)"
        ))
    
    # Create node traces
    node_x, node_y, node_text, node_hover, node_colors, node_sizes = [], [], [], [], [], []
    
    for node in nodes:
        x, y = pos[node]
        node_x.append(x)
        node_y.append(y)
        
        data = G.nodes[node]
        node_type = data.get("node_type", "evidence")
        node_colors.append(color_map.get(node_type, "#3b82f6"))
        
        # Labels
        label = data.get("label", node)
        node_text.append(label)
        
        # Hover text
        hover_parts = [f"<b>{node_type.upper()}</b>"]
        hover_parts.append(f"<br>{data.get('full_text', '')[:200]}")
        if "score" in data and node_type == "evidence":
            hover_parts.append(f"<br><b>Score:</b> {data['score']:.4f}")
        if "hop" in data:
            hover_parts.append(f"<br><b>Hop:</b> {data['hop']}")
        if "doc_id" in data:
            hover_parts.append(f"<br><b>Source:</b> {data['doc_id']}")
        if "query" in data and data["query"]:
            hover_parts.append(f"<br><b>Query:</b> {data['query'][:80]}")
        node_hover.append("".join(hover_parts))
        
        # Sizes
        if node_type == "claim":
            node_sizes.append(40)
        elif node_type == "verdict":
            node_sizes.append(45)
        else:
            node_sizes.append(30 + data.get("score", 0) * 20)
    
    node_trace = go.Scatter(
        x=node_x, y=node_y,
        mode="markers+text",
        hoverinfo="text",
        hovertext=node_hover,
        text=["" for _ in nodes],  # Labels shown below
        textposition="middle right",
        marker=dict(
            size=node_sizes,
            color=node_colors,
            line=dict(width=2, color="rgba(255,255,255,0.3)"),
            opacity=0.9,
        ),
    )
    
    # Side labels
    label_annotations = []
    for i, node in enumerate(nodes):
        data = G.nodes[node]
        label = data.get("label", node)
        label_annotations.append(dict(
            x=pos[node][0] + 0.15,
            y=pos[node][1],
            text=f"<b>{label}</b>",
            showarrow=False,
            xanchor="left",
            font=dict(size=12, color=color_map.get(data.get("node_type", "evidence"), "#3b82f6")),
        ))
    
    # Figure
    fig = go.Figure(
        data=[edge_trace, node_trace],
        layout=go.Layout(
            title=dict(
                text="Evidence Chain Visualization",
                font=dict(size=20, color="#f1f5f9", family="Inter"),
            ),
            showlegend=False,
            hovermode="closest",
            margin=dict(b=20, l=20, r=250, t=60),
            annotations=annotations + label_annotations,
            xaxis=dict(showgrid=False, zeroline=False, showticklabels=False, range=[-1, 5]),
            yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
            paper_bgcolor="#0a0e1a",
            plot_bgcolor="#0a0e1a",
            font=dict(color="#f1f5f9"),
        ),
    )
    
    fig.write_html(output_path, include_plotlyjs="cdn")
    print(f"📊 Visualization saved to: {output_path}")
    return fig


def main():
    parser = argparse.ArgumentParser(description="Visualize evidence chains")
    parser.add_argument("--claim", type=str, 
                        default="Albert Einstein won the Nobel Prize for relativity",
                        help="Claim to verify and visualize")
    parser.add_argument("--output", type=str, default="evidence_chain.html",
                        help="Output HTML file path")
    parser.add_argument("--no-browser", action="store_true",
                        help="Don't open browser after generating")
    args = parser.parse_args()
    
    print("=" * 60)
    print("  Evidence Chain Visualization")
    print("=" * 60)
    
    # Initialize pipeline
    print(f"\n🔧 Initializing pipeline...")
    from src.verification.pipeline import FactVerificationPipeline
    
    pipeline = FactVerificationPipeline(use_wikipedia=True, use_dpr=False)
    pipeline.setup_wikipedia()
    print("   Pipeline ready!")
    
    # Verify claim
    print(f"\n📋 Claim: \"{args.claim}\"")
    print("   Verifying...")
    
    result = pipeline.verify(args.claim)
    
    verdict = result["verdict"]
    confidence = result["confidence"]
    chain_data = result["evidence_chain"]
    evidence_nodes = chain_data.get("evidence_chain", [])
    
    print(f"   ✅ Verdict: {verdict} ({confidence:.1%} confidence)")
    print(f"   📎 Evidence: {len(evidence_nodes)} pieces")
    
    # Build graph
    G = create_chain_graph(args.claim, evidence_nodes, verdict, confidence)
    
    # Visualize
    output_path = str(project_root / args.output)
    visualize_chain(G, output_path)
    
    # Open in browser
    if not args.no_browser:
        import webbrowser
        webbrowser.open(f"file://{output_path}")
    
    print("\nDone! 🎉")


if __name__ == "__main__":
    main()
