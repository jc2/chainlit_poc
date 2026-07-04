import { Card, CardHeader, CardTitle, CardDescription, CardContent } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import { CalendarCheck, Clock, Stethoscope, User, ExternalLink } from "lucide-react";

// Shown when an appointment is successfully booked through the EHR.
// `props` are injected globally by Chainlit.
export default function AppointmentCardV2() {
  const Row = ({ icon, label, value }) => (
    <div className="flex items-center gap-2 text-sm">
      <span className="text-muted-foreground">{icon}</span>
      <span className="text-muted-foreground">{label}</span>
      <span className="ml-auto font-medium">{value || "—"}</span>
    </div>
  );

  return (
    <Card className="w-full max-w-md border-primary/30">
      <CardHeader className="pb-2">
        <CardTitle className="flex items-center gap-2 text-base">
          <CalendarCheck className="h-5 w-5 text-primary" /> Appointment booked
        </CardTitle>
        <CardDescription>Your visit is confirmed.</CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-2">
        <Row icon={<Stethoscope className="h-4 w-4" />} label="Specialty" value={props.specialty} />
        <Row icon={<User className="h-4 w-4" />} label="Doctor" value={props.doctor_name} />
        <Row icon={<CalendarCheck className="h-4 w-4" />} label="Date" value={props.date} />
        <Row icon={<Clock className="h-4 w-4" />} label="Time" value={props.time} />
        <div className="flex justify-end pt-1">
          <Badge variant="outline" className="font-mono">{props.patient_id}</Badge>
        </div>
        {props.view_url && (
          <a
            href={props.view_url}
            target="_blank"
            rel="noreferrer noopener"
            className="mt-1 inline-flex w-full items-center justify-center gap-2 rounded-md bg-primary px-4 py-2 text-sm font-medium text-primary-foreground shadow-sm transition-colors hover:opacity-90"
          >
            <ExternalLink className="h-4 w-4" /> View appointment
          </a>
        )}
      </CardContent>
    </Card>
  );
}
