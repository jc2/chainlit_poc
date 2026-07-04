import { Card, CardHeader, CardTitle, CardDescription, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { LifeBuoy, ExternalLink, AlertTriangle } from "lucide-react";

// Shown when a request is handed off to a human: either a freshly created
// escalation (report_human_escalation) or a pre-existing pending case that blocks
// the flow (check_pending_escalation). `props` are injected globally by Chainlit.
export default function EscalationCard() {
  const pending = Boolean(props.pending);
  const title = pending ? "Open case in progress" : "Connected to a human";
  const description = pending
    ? "You already have a case our team is reviewing."
    : "A staff member will follow up on your request.";
  const statusLabel = props.status || (pending ? "PENDING" : "NEW");
  const detail = props.reason || props.initial_intent;

  return (
    <Card className="w-full max-w-md border-amber-500/40">
      <CardHeader className="pb-2">
        <CardTitle className="flex items-center gap-2 text-base">
          <LifeBuoy className="h-5 w-5 text-amber-500" /> {title}
        </CardTitle>
        <CardDescription>{description}</CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-3">
        {detail && (
          <div className="flex items-start gap-2 text-sm text-muted-foreground">
            <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-500" />
            <span>{detail}</span>
          </div>
        )}
        <div className="flex items-center justify-between text-sm text-muted-foreground">
          <span>Status</span>
          <Badge variant="outline" className="gap-1">{statusLabel}</Badge>
        </div>
        {props.escalation_id && (
          <div className="flex items-center justify-between text-sm text-muted-foreground">
            <span>Case ID</span>
            <span className="font-mono text-foreground">{props.escalation_id}</span>
          </div>
        )}
        {props.view_url && (
          <a
            href={props.view_url}
            target="_blank"
            rel="noreferrer noopener"
            className="inline-flex w-full items-center justify-center gap-2 rounded-md bg-amber-500 px-4 py-2 text-sm font-medium text-white shadow-sm transition-colors hover:bg-amber-600"
          >
            <ExternalLink className="h-4 w-4" /> View your case
          </a>
        )}
      </CardContent>
    </Card>
  );
}
