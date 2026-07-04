import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Coins } from "lucide-react";

// Cumulative token usage for the whole session as a donut, shown in the right
// sidebar. Drawn with a pure CSS conic-gradient (Chainlit custom elements cannot
// import chart libraries like recharts). `props` are injected globally.
export default function SessionUsageDonut() {
  const input = props.input_tokens || 0;
  const reasoning = props.reasoning_tokens || 0;
  const answer =
    props.answer_tokens != null
      ? props.answer_tokens
      : Math.max((props.output_tokens || 0) - reasoning, 0);
  const total = input + reasoning + answer;

  // Non-overlapping slices (reasoning is a subset of output -> reasoning + answer
  // so the donut sums to the real total without double-counting).
  const slices = [
    { name: "Input", value: input, color: "#0ea5e9" }, // sky-500
    { name: "Reasoning", value: reasoning, color: "#f59e0b" }, // amber-500
    { name: "Answer", value: answer, color: "#10b981" }, // emerald-500
  ];

  const pct = (v) => (total ? (v / total) * 100 : 0);

  // Build the conic-gradient stops from cumulative percentages.
  let acc = 0;
  const stops = slices
    .map((s) => {
      const start = acc;
      acc += pct(s.value);
      return `${s.color} ${start}% ${acc}%`;
    })
    .join(", ");
  const donut = total
    ? `conic-gradient(${stops})`
    : "conic-gradient(var(--muted) 0% 100%)";

  const Tile = ({ label, value }) => (
    <div className="flex flex-col gap-0.5 rounded-lg border bg-card p-2">
      <span className="text-[10px] uppercase tracking-wide text-muted-foreground">{label}</span>
      <span className="text-sm font-semibold">{value}</span>
    </div>
  );

  return (
    <Card className="w-full">
      <CardHeader className="pb-2">
        <CardTitle className="flex items-center gap-2 text-sm">
          <Coins className="h-4 w-4 text-primary" /> Session usage
        </CardTitle>
      </CardHeader>
      <CardContent className="flex flex-col gap-3">
        <div className="relative mx-auto" style={{ width: 150, height: 150 }}>
          <div className="h-full w-full rounded-full" style={{ background: donut }} />
          {/* donut hole with the total in the center */}
          <div
            className="absolute flex flex-col items-center justify-center rounded-full bg-card"
            style={{ inset: 26 }}
          >
            <span className="text-xl font-bold leading-none">{total.toLocaleString()}</span>
            <span className="text-[10px] text-muted-foreground">
              {total ? "tokens" : "no usage yet"}
            </span>
          </div>
        </div>

        <div className="flex flex-col gap-1">
          {slices.map((s, i) => (
            <div key={i} className="flex items-center gap-2 text-xs">
              <span className="h-2.5 w-2.5 rounded-full" style={{ background: s.color }} />
              <span className="text-muted-foreground">{s.name}</span>
              <span className="ml-auto font-medium">
                {s.value.toLocaleString()} · {Math.round(pct(s.value))}%
              </span>
            </div>
          ))}
        </div>

        <div className="grid grid-cols-2 gap-2">
          <Tile label="Turns" value={props.turns ?? 0} />
          <Tile label="Cost (USD)" value={`$${Number(props.cost_usd || 0).toFixed(4)}`} />
        </div>
      </CardContent>
    </Card>
  );
}
