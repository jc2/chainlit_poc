import { Card, CardHeader, CardTitle, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import {
  UserCheck,
  CalendarClock,
  Pill,
  LifeBuoy,
  ExternalLink,
  CheckCircle2,
} from "lucide-react";

// Shown when the front-desk agent verifies the patient against clinic records.
// Also summarizes the pending items identify_patient returned (appointments,
// refills, open escalations). `props` are injected globally by Chainlit.
export default function PatientCard() {
  const appointments = props.pending_appointments || [];
  const refills = props.pending_refills || [];
  const escalations = props.pending_escalations || [];
  const hasEscalation = Boolean(props.has_escalation) || escalations.length > 0;

  const LinkChip = ({ url, children }) =>
    url ? (
      <a
        href={url}
        target="_blank"
        rel="noreferrer noopener"
        className="inline-flex items-center gap-1 text-xs font-medium text-primary hover:underline"
      >
        {children} <ExternalLink className="h-3 w-3" />
      </a>
    ) : (
      <span className="text-xs font-medium text-foreground">{children}</span>
    );

  const SummaryRow = ({ icon, label, count, accent }) => (
    <div className="flex items-center gap-2 text-sm">
      <span className={accent}>{icon}</span>
      <span className="text-muted-foreground">{label}</span>
      <Badge variant="outline" className="ml-auto font-mono">
        {count}
      </Badge>
    </div>
  );

  return (
    <Card className="w-full max-w-md border-emerald-500/30">
      <CardHeader className="pb-2">
        <CardTitle className="flex items-center gap-2 text-base">
          <UserCheck className="h-5 w-5 text-emerald-500" /> Patient verified
        </CardTitle>
      </CardHeader>
      <CardContent className="flex flex-col gap-3">
        <div className="flex items-center justify-between">
          <div className="flex flex-col">
            <span className="text-lg font-semibold">{props.patient_name || "Patient"}</span>
            <span className="text-xs text-muted-foreground">
              Identity confirmed against clinic records
            </span>
          </div>
          <Badge variant="outline" className="font-mono">{props.patient_id}</Badge>
        </div>

        <div className="flex flex-col gap-2 rounded-lg border bg-muted/30 p-3">
          <span className="text-[10px] font-semibold uppercase tracking-wide text-muted-foreground">
            Account summary
          </span>
          <SummaryRow
            icon={<CalendarClock className="h-4 w-4" />}
            label="Pending appointments"
            count={appointments.length}
            accent="text-sky-500"
          />
          {appointments.slice(0, 2).map((a, i) => (
            <div key={i} className="flex items-center justify-between pl-6 text-xs text-muted-foreground">
              <span>
                {[a.specialty, a.date, a.start_time].filter(Boolean).join(" · ") || "Appointment"}
              </span>
              <LinkChip url={a.view_url}>View</LinkChip>
            </div>
          ))}

          <SummaryRow
            icon={<Pill className="h-4 w-4" />}
            label="Pending refills"
            count={refills.length}
            accent="text-amber-500"
          />
          {refills.slice(0, 2).map((r, i) => (
            <div key={i} className="flex items-center justify-between pl-6 text-xs text-muted-foreground">
              <span>{r.medication || "Refill"}</span>
              <LinkChip url={r.view_url}>View</LinkChip>
            </div>
          ))}

          <div className="flex items-center gap-2 text-sm">
            <span className={hasEscalation ? "text-amber-500" : "text-emerald-500"}>
              {hasEscalation ? <LifeBuoy className="h-4 w-4" /> : <CheckCircle2 className="h-4 w-4" />}
            </span>
            <span className="text-muted-foreground">Human escalation</span>
            <Badge
              variant="outline"
              className={`ml-auto ${hasEscalation ? "text-amber-600" : "text-emerald-600"}`}
            >
              {hasEscalation ? "Open" : "None"}
            </Badge>
          </div>
          {escalations.slice(0, 1).map((e, i) => (
            <div key={i} className="flex items-center justify-between pl-6 text-xs text-muted-foreground">
              <span>{e.initial_intent || e.escalation_id || "Case"}</span>
              <LinkChip url={e.view_url}>View case</LinkChip>
            </div>
          ))}
        </div>
      </CardContent>
    </Card>
  );
}
