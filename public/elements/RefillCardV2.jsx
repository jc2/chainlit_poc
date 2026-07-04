import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Pill, CheckCircle2, Clock, ExternalLink } from "lucide-react";

// Shown when a medication refill is approved or pending provider review.
// `props` are injected globally by Chainlit.
export default function RefillCardV2() {
  const isPending = props.status === "PENDING";
  const borderClass = isPending ? "border-amber-500/30" : "border-emerald-500/30";
  const iconClass = isPending ? "text-amber-500" : "text-emerald-500";
  const title = isPending ? "Refill pending review" : "Refill approved";
  const StatusIcon = isPending ? Clock : CheckCircle2;
  const buttonClass = isPending
    ? "bg-amber-500 hover:bg-amber-600"
    : "bg-emerald-500 hover:bg-emerald-600";

  return (
    <Card className={`w-full max-w-md ${borderClass}`}>
      <CardHeader className="pb-2">
        <CardTitle className="flex items-center gap-2 text-base">
          <Pill className={`h-5 w-5 ${iconClass}`} /> {title}
        </CardTitle>
      </CardHeader>
      <CardContent className="flex flex-col gap-2">
        <div className="flex items-center justify-between">
          <span className="text-lg font-semibold">{props.medication}</span>
          <Badge className="gap-1">
            <StatusIcon className="h-3.5 w-3.5" /> {props.status || "APPROVED"}
          </Badge>
        </div>
        {isPending && props.reason && (
          <p className="text-sm text-muted-foreground">{props.reason}</p>
        )}
        {!isPending && props.refills_remaining != null && (
          <div className="flex items-center justify-between text-sm text-muted-foreground">
            <span>Refills remaining</span>
            <span className="font-medium text-foreground">{props.refills_remaining}</span>
          </div>
        )}
        <div className="flex items-center justify-between text-sm text-muted-foreground">
          <span>Request ID</span>
          <span className="font-mono">{props.refill_request_id}</span>
        </div>
        {props.view_url && (
          <a
            href={props.view_url}
            target="_blank"
            rel="noreferrer noopener"
            className={`mt-1 inline-flex w-full items-center justify-center gap-2 rounded-md px-4 py-2 text-sm font-medium text-white shadow-sm transition-colors ${buttonClass}`}
          >
            <ExternalLink className="h-4 w-4" /> View refill
          </a>
        )}
      </CardContent>
    </Card>
  );
}
