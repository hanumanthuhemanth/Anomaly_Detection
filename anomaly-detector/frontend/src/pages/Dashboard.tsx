import { AlertFeed } from '@/components/AlertFeed';
import { LiveScoreChart } from '@/components/LiveScoreChart';
import { StatsBar } from '@/components/StatsBar';

export function Dashboard(): JSX.Element {
  return (
    <div className="space-y-4">
      <StatsBar />
      <LiveScoreChart />
      <AlertFeed />
    </div>
  );
}
