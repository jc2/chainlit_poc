import { Card, CardHeader, CardTitle, CardDescription, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { Workflow, ClipboardList } from "lucide-react";

// Shown when a request was delegated to an OFFLINE CollaborationWorkflow
// instance (start_workflow): staff/bots resolve it outside this session.
// `props` are injected globally by Chainlit.
export default function WorkflowCard() {
  return (
    <Card className="w-full max-w-md border-sky-500/40">
      <CardHeader className="pb-2">
        <CardTitle className="flex items-center gap-2 text-base">
          <Workflow className="h-5 w-5 text-sky-500" /> Request sent to our team
        </CardTitle>
        <CardDescription>
          Your request was received and will be worked on offline.
        </CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-3">
        {props.summary && (
          <div className="flex items-start gap-2 text-sm text-muted-foreground">
            <ClipboardList className="mt-0.5 h-4 w-4 shrink-0 text-sky-500" />
            <span>{props.summary}</span>
          </div>
        )}
        {props.workflow_name && (
          <div className="flex items-center justify-between text-sm text-muted-foreground">
            <span>Process</span>
            <Badge variant="outline">{props.workflow_name}</Badge>
          </div>
        )}
        {props.instance_id && (
          <div className="flex items-center justify-between text-sm text-muted-foreground">
            <span>Reference</span>
            <span className="font-mono text-foreground">#{props.instance_id}</span>
          </div>
        )}
        {props.label && (
          <div className="flex items-center justify-between text-sm text-muted-foreground">
            <span>Label</span>
            <span className="text-foreground">{props.label}</span>
          </div>
        )}
      </CardContent>
    </Card>
  );
}
