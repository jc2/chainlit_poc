// UsageCard — per-answer metrics widget (Chainlit CustomElement).
// `props` is injected globally by Chainlit (do NOT take it as a function arg).
// NOTE: recharts is NOT available in Chainlit 2.11's element bundle (verified:
// "Module not found: 'recharts'"), so the donut is hand-rolled with plain SVG.
// shadcn (@/components/ui/*) and lucide-react ARE available.
import { Card, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Brain, Coins, Clock, Repeat, Wrench } from "lucide-react";

export default function UsageCard() {
  const p = props || {};
  const inTok = p.input_tokens ?? 0;
  const reTok = p.reasoning_tokens ?? 0;
  const txTok = p.text_tokens ?? 0;
  const total = p.total_tokens ?? inTok + reTok + txTok;

  const usd = (n) => "$" + Number(n ?? 0).toFixed(6);

  // --- Hand-rolled SVG donut -------------------------------------------------
  const segments = [
    { label: "Prompt", value: inTok, color: "#60a5fa" },
    { label: "Reasoning", value: reTok, color: "#c084fc" },
    { label: "Output", value: txTok, color: "#34d399" },
  ];
  const sum = segments.reduce((a, s) => a + s.value, 0) || 1;
  const size = 130;
  const stroke = 18;
  const r = (size - stroke) / 2;
  const circ = 2 * Math.PI * r;
  let offset = 0; // running offset around the ring

  const Legend = ({ color, label, value }) => (
    <div className="flex items-center justify-between text-xs">
      <span className="flex items-center gap-1.5">
        <span className="inline-block h-2 w-2 rounded-full" style={{ background: color }} />
        {label}
      </span>
      <span className="font-mono text-muted-foreground">{Number(value).toLocaleString()} tok</span>
    </div>
  );

  return (
    <Card className="w-full max-w-xl border-muted bg-card/40">
      <CardContent className="p-4">
        {/* Header: model + total cost */}
        <div className="mb-2 flex items-center justify-between">
          <div className="flex items-center gap-2 text-sm font-medium">
            <Brain className="h-4 w-4 text-purple-400" />
            <span className="font-mono">{p.model}</span>
          </div>
          <Badge className="gap-1 font-mono">
            <Coins className="h-3 w-3" />
            {usd(p.cost_total)}
          </Badge>
        </div>

        <div className="grid grid-cols-2 items-center gap-3">
          {/* Donut (SVG) with total in the center */}
          <div className="relative mx-auto" style={{ width: size, height: size }}>
            <svg width={size} height={size} viewBox={`0 0 ${size} ${size}`}>
              <g transform={`rotate(-90 ${size / 2} ${size / 2})`}>
                <circle cx={size / 2} cy={size / 2} r={r} fill="none" stroke="#27272a" strokeWidth={stroke} />
                {segments.map((s, i) => {
                  const len = (s.value / sum) * circ;
                  const el = (
                    <circle
                      key={i}
                      cx={size / 2}
                      cy={size / 2}
                      r={r}
                      fill="none"
                      stroke={s.color}
                      strokeWidth={stroke}
                      strokeDasharray={`${len} ${circ - len}`}
                      strokeDashoffset={-offset}
                    />
                  );
                  offset += len;
                  return el;
                })}
              </g>
            </svg>
            <div className="absolute inset-0 flex flex-col items-center justify-center">
              <span className="text-lg font-semibold leading-none">{Number(total).toLocaleString()}</span>
              <span className="text-[10px] text-muted-foreground">tokens</span>
            </div>
          </div>

          {/* Legend + breakdown */}
          <div className="space-y-1.5">
            <Legend color="#60a5fa" label="Prompt (input)" value={inTok} />
            <Legend color="#c084fc" label="Reasoning" value={reTok} />
            <Legend color="#34d399" label="Output" value={txTok} />
          </div>
        </div>

        {/* Footer badges: cost breakdown + latency + requests + tools */}
        <div className="mt-3 flex flex-wrap gap-1.5">
          <Badge variant="outline" className="font-mono text-xs">in {usd(p.cost_input)}</Badge>
          <Badge variant="outline" className="font-mono text-xs">out {usd(p.cost_output)}</Badge>
          <Badge variant="secondary" className="gap-1 text-xs">
            <Clock className="h-3 w-3" />
            {p.latency_s}s
          </Badge>
          <Badge variant="secondary" className="gap-1 text-xs">
            <Repeat className="h-3 w-3" />
            {p.requests} req
          </Badge>
          {p.tool_calls > 0 && (
            <Badge variant="secondary" className="gap-1 text-xs">
              <Wrench className="h-3 w-3" />
              {p.tool_calls} tools
            </Badge>
          )}
        </div>

        <div className="mt-2 text-[10px] text-muted-foreground">
          Price: ${p.price_input_1m}/1M in · ${p.price_output_1m}/1M out · cost computed from usage
        </div>
      </CardContent>
    </Card>
  );
}
