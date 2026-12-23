import { formatScore } from '../lib/format';

interface Props {
  /** Model score for "AI-generated", 0..1. */
  pAi: number;
  id?: string;
}

/**
 * The verdict scale: real on the left, AI on the right. The needle is the
 * "|" from the wordmark, slid to where the model put this photo.
 */
export function Meter({ pAi, id }: Props) {
  const value = Math.round(pAi * 100);
  const pos = Math.min(98.5, Math.max(1.5, pAi * 100));
  return (
    <div className="meter">
      <div
        className="meter-track"
        role="meter"
        id={id}
        aria-label="AI-generated score"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={value}
        aria-valuetext={`${formatScore(pAi)} AI-generated score`}
      >
        <span className="meter-zone" aria-hidden="true" />
        <span className="meter-needle" style={{ left: `${pos}%` }} aria-hidden="true" />
      </div>
      <div className="meter-scale" aria-hidden="true">
        <span>real</span>
        <span>can’t tell</span>
        <span>AI</span>
      </div>
    </div>
  );
}
