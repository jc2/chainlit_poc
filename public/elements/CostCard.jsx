import { Card, CardHeader, CardTitle, CardDescription, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { DollarSign, Stethoscope } from "lucide-react";

// Shown when the billing agent estimates the visit's out-of-pocket cost.
// `props` are injected globally by Chainlit.
export default function CostCard() {
  const cost = props.estimated_cost;
  return (
    <Card className="w-full max-w-md border-amber-500/30">
      <CardHeader className="pb-2">
        <CardTitle className="flex items-center gap-2 text-base">
          <DollarSign className="h-5 w-5 text-amber-500" /> Estimated cost
        </CardTitle>
        <CardDescription>Fixed out-of-pocket estimate.</CardDescription>
      </CardHeader>
      <CardContent className="flex items-center justify-between">
        <div className="flex flex-col">
          <span className="text-3xl font-bold">
            {cost !== null && cost !== undefined ? `$${Number(cost).toFixed(2)}` : "—"}
          </span>
          <span className="text-xs text-muted-foreground">{props.currency || "USD"}</span>
        </div>
        {props.specialty && (
          <Badge variant="outline" className="gap-1">
            <Stethoscope className="h-3.5 w-3.5" /> {props.specialty}
          </Badge>
        )}
      </CardContent>
    </Card>
  );
}
