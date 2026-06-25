// SessionStats — cumulative metrics for the whole session, rendered in the
// ElementSidebar (side panel). `props` is injected globally by Chainlit.
import { Card, CardContent } from "@/components/ui/card";
import { MessageSquare, Coins, Cpu, Brain, Wrench } from "lucide-react";

export default function SessionStats() {
  const p = props || {};
  const usd = (n) => "$" + Number(n ?? 0).toFixed(6);
  const num = (n) => Number(n ?? 0).toLocaleString();

  // One stat tile. Helper component (the default export stays single).
  const Stat = ({ icon, label, value, accent }) => (
    <Card className="border-muted bg-card/40">
      <CardContent className="flex items-center gap-3 p-3">
        <div className={`rounded-md p-2 ${accent}`}>{icon}</div>
        <div className="min-w-0">
          <div className="truncate text-lg font-semibold leading-none">{value}</div>
          <div className="mt-1 text-xs text-muted-foreground">{label}</div>
        </div>
      </CardContent>
    </Card>
  );

  return (
    <div className="space-y-2">
      <div className="px-1 text-xs text-muted-foreground">
        Running totals for this whole conversation (the card under each answer
        shows that single turn). Reopens after every message.
      </div>
      <div className="px-1 text-xs text-muted-foreground">
        Model: <span className="font-mono">{p.model}</span>
      </div>

      <Stat
        icon={<Coins className="h-4 w-4 text-amber-400" />}
        label="Total cost (USD)"
        value={usd(p.total_cost)}
        accent="bg-amber-500/10"
      />
      <Stat
        icon={<Cpu className="h-4 w-4 text-blue-400" />}
        label="Total tokens"
        value={num(p.total_tokens)}
        accent="bg-blue-500/10"
      />
      <Stat
        icon={<Brain className="h-4 w-4 text-purple-400" />}
        label="Reasoning tokens"
        value={num(p.total_reasoning_tokens)}
        accent="bg-purple-500/10"
      />
      <div className="grid grid-cols-2 gap-2">
        <Stat
          icon={<MessageSquare className="h-4 w-4 text-emerald-400" />}
          label="Messages"
          value={num(p.n_messages)}
          accent="bg-emerald-500/10"
        />
        <Stat
          icon={<Wrench className="h-4 w-4 text-rose-400" />}
          label="Tool calls"
          value={num(p.n_tool_calls)}
          accent="bg-rose-500/10"
        />
      </div>
    </div>
  );
}
