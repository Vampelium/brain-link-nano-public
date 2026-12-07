"""Optional offline population/cell SVG visualization; no web service required."""
import argparse
import html
import json
import math
from pathlib import Path
from backend.persistence.checkpoints import load_checkpoint


def render_graph(graph):
    nodes=graph['nodes'][:2000]; edges=graph['edges'][:2000]
    positions={node['id']:(450+280*math.cos(2*math.pi*i/max(1,len(nodes))),
                            350+280*math.sin(2*math.pi*i/max(1,len(nodes)))) for i,node in enumerate(nodes)}
    drawing=[]
    for edge in edges:
        if edge['source'] not in positions or edge['target'] not in positions: continue
        x1,y1=positions[edge['source']]; x2,y2=positions[edge['target']]
        strength=float(edge.get('strength',abs(edge['weight'])))
        if not math.isfinite(strength): raise ValueError('nonfinite graph weight')
        color='#dc5757' if edge['weight']<0 else '#6f88bd'
        drawing.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{color}" stroke-width="{1+5*min(1,abs(strength)):.2f}" opacity=".6" marker-end="url(#arrow)"/>')
    for node in nodes:
        x,y=positions[node['id']]; activity=float(node['activity'])
        if not math.isfinite(activity): raise ValueError('nonfinite graph activity')
        activity=max(0,min(1,activity)); label=html.escape(str(node.get('label',node['id'])))
        drawing.append(f'<g><title>{label}: activity {activity:.4f}</title><circle cx="{x:.1f}" cy="{y:.1f}" r="{8+10*activity:.1f}" fill="rgb({int(220-150*activity)}, {int(225-70*activity)}, 235)" stroke="#314866"/><text x="{x+13:.1f}" y="{y+4:.1f}" font-size="12">{label}</text></g>')
    scope=html.escape(str(graph.get('scope','graph')))
    return ('<!doctype html><html><meta charset="utf-8"><title>brain.link connectivity</title>'
            '<style>body{font:16px system-ui;margin:24px;background:#f5f7fb;color:#26354c}svg{max-width:100%;background:white;border:1px solid #cdd5e2}</style>'
            f'<h1>brain.link Nano — {scope}</h1><p>Node color/size: activity. Edge thickness: strength. Red: net inhibition. Arrows: direction.</p>'
            '<svg viewBox="0 0 900 720" role="img" aria-label="Neural connectivity"><defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="4" markerHeight="4" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#6f88bd"/></marker></defs>'
            +''.join(drawing)+'</svg>'
            f'<p>{len(nodes)} displayed nodes, {len(edges)} displayed edges. Truncated: {bool(graph.get("truncated",False))}.</p></html>')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    inputs=parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--checkpoint',type=Path); inputs.add_argument('--graph-json',type=Path)
    parser.add_argument('--population',type=int,help='Drill into one population in a checkpoint')
    parser.add_argument('--limit',type=int,default=200)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.graph_json and args.population is not None: parser.error('population drill-down requires a checkpoint')
    graph=(load_checkpoint(args.checkpoint).population_graph(args.population,args.limit)
           if args.checkpoint else json.loads(args.graph_json.read_text(encoding='utf-8')))
    args.output.write_text(render_graph(graph),encoding='utf-8')
    print(str(args.output))


if __name__=='__main__': main()
