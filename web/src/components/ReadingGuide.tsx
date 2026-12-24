export const MODEL_CARD_URL =
  'https://github.com/vas2000-personal/reality-check/blob/main/docs/MODEL-CARD.md';

/** Short "how to read this result / limits" panel. Long form lives in the model card. */
export function ReadingGuide() {
  return (
    <section className="guide" aria-labelledby="guide-title" data-testid="reading-guide">
      <h2 id="guide-title">How to read this result</h2>
      <dl className="guide-list">
        <div>
          <dt>The AI score is a lean, not a probability.</dt>
          <dd>
            A score of 97% does not mean a 97% chance. The model is uncalibrated and often sits at the
            extremes even when it is wrong.
          </dd>
        </div>
        <div>
          <dt>“Too close to call” means it does not know.</dt>
          <dd>The model is less than 70% sure either way. Treat that as no answer.</dd>
        </div>
        <div>
          <dt>The heatmap shows what moved the score.</dt>
          <dd>It is not a map of where a photo was edited.</dd>
        </div>
        <div>
          <dt>Where it breaks.</dt>
          <dd>
            It learned from older (StyleGAN-era) AI faces. It is unreliable on images from diffusion tools,
            on face swaps, and on photos that are heavily edited, filtered, screenshotted or recompressed.
          </dd>
        </div>
        <div>
          <dt>Never use it to decide something about a person.</dt>
          <dd>Not as evidence, not for legal, school, hiring or identity checks.</dd>
        </div>
      </dl>
      <p className="muted">
        <a href={MODEL_CARD_URL} target="_blank" rel="noopener noreferrer">
          Read the model card
        </a>{' '}
        for its training data, measured accuracy and known failure modes.
      </p>
    </section>
  );
}
