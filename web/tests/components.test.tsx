import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import App from '../src/App';
import { Meter } from '../src/components/Meter';
import { MODEL_CARD_URL, ReadingGuide } from '../src/components/ReadingGuide';
import { ResultCard } from '../src/components/ResultCard';
import { HISTORY_KEY } from '../src/lib/history';
import { HEATMAP_OFF, type CheckItem } from '../src/lib/items';
import { FakeXHR, MODEL, file, fileError, prediction, response } from './fixtures';

function item(overrides: Partial<CheckItem> = {}): CheckItem {
  return {
    id: 'one',
    file: file('face.jpg'),
    url: 'blob:face',
    crop: true,
    status: 'done',
    progress: 1,
    result: prediction(),
    error: null,
    heatmap: HEATMAP_OFF,
    ...overrides,
  };
}

const noop = () => undefined;

describe('Meter', () => {
  it('exposes the score as an accessible meter', () => {
    render(<Meter pAi={0.92} />);
    const m = screen.getByRole('meter', { name: 'AI-generated score' });
    expect(m).toHaveAttribute('aria-valuenow', '92');
    expect(m).toHaveAttribute('aria-valuemin', '0');
    expect(m).toHaveAttribute('aria-valuemax', '100');
    expect(m).toHaveAttribute('aria-valuetext', '92% AI-generated score');
  });
});

describe('ResultCard', () => {
  it('shows verdict, score, explanation and warnings', () => {
    render(
      <ResultCard
        item={item({ result: prediction({ warnings: ['multiple_faces'] }) })}
        onToggleHeatmap={noop}
        onRemove={noop}
        onRetry={noop}
      />,
    );
    const card = screen.getByRole('article', { name: 'AI-generated' });
    expect(within(card).getByText('97%')).toBeInTheDocument();
    expect(within(card).getByText('Very likely AI-generated.')).toBeInTheDocument();
    expect(within(card).getByText(/More than one face/)).toBeInTheDocument();
    expect(within(card).getByTitle('Region the model checked')).toBeInTheDocument();
  });

  it('marks a real photo and skips the face box when the whole image was scored', () => {
    render(
      <ResultCard
        item={item({
          result: prediction({
            label: 'real',
            p_ai: 0.003,
            verdict: 'very_likely',
            explanation: 'Very likely a real photo.',
            face: { found: false, count: 0, box: null, crop_box: null },
            warnings: ['no_face_found'],
          }),
        })}
        onToggleHeatmap={noop}
        onRemove={noop}
        onRetry={noop}
      />,
    );
    expect(screen.getByRole('article', { name: 'Real photo' })).toHaveAttribute('data-label', 'real');
    expect(screen.getByText('<1%')).toBeInTheDocument();
    expect(screen.queryByTitle('Region the model checked')).toBeNull();
    expect(screen.getByText(/No face was found/)).toBeInTheDocument();
  });

  it('toggles the heatmap and controls its strength', async () => {
    const user = userEvent.setup();
    const onToggle = vi.fn();
    const { rerender } = render(
      <ResultCard item={item()} onToggleHeatmap={onToggle} onRemove={noop} onRetry={noop} />,
    );
    await user.click(screen.getByRole('button', { name: 'Show heatmap' }));
    expect(onToggle).toHaveBeenCalledWith('one');

    rerender(
      <ResultCard
        item={item({ heatmap: { show: true, loading: false, src: 'data:image/png;base64,AA', error: null } })}
        onToggleHeatmap={onToggle}
        onRemove={noop}
        onRetry={noop}
      />,
    );
    expect(screen.getByRole('button', { name: 'Hide heatmap' })).toHaveAttribute('aria-pressed', 'true');
    const heat = screen.getByAltText(/Heatmap of the regions/);
    expect(heat).toHaveStyle({ opacity: '0.8' });
    const slider = screen.getByRole('slider', { name: 'Heatmap strength' });
    fireEvent.change(slider, { target: { value: '25' } });
    expect(heat).toHaveStyle({ opacity: '0.25' });
    fireEvent.change(slider, { target: { value: '0' } });
    expect(heat).toHaveStyle({ opacity: '0' });
  });

  it('shows a failure with retry', async () => {
    const user = userEvent.setup();
    const onRetry = vi.fn();
    render(
      <ResultCard
        item={item({ status: 'failed', result: null, error: 'The image could not be decoded.' })}
        onToggleHeatmap={noop}
        onRemove={noop}
        onRetry={onRetry}
      />,
    );
    expect(screen.getByRole('article', { name: 'Could not check this photo' })).toBeInTheDocument();
    expect(screen.getByText('The image could not be decoded.')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Try again' }));
    expect(onRetry).toHaveBeenCalledWith('one');
  });

  it('shows upload progress while pending', () => {
    render(
      <ResultCard
        item={item({ status: 'uploading', progress: 0.4, result: null })}
        onToggleHeatmap={noop}
        onRemove={noop}
        onRetry={noop}
      />,
    );
    const card = screen.getByRole('article', { name: 'Sending' });
    expect(card).toHaveAttribute('aria-busy', 'true');
    expect(screen.getByRole('progressbar', { name: 'Upload progress' })).toHaveAttribute('value', '0.4');
  });
});

describe('ReadingGuide', () => {
  it('explains the score and links the model card in a new tab', () => {
    render(<ReadingGuide />);
    const panel = screen.getByRole('region', { name: 'How to read this result' });
    expect(within(panel).getByText(/lean, not a probability/)).toBeInTheDocument();
    expect(within(panel).getByText(/Never use it to decide something about a person/)).toBeInTheDocument();
    const link = within(panel).getByRole('link', { name: 'Read the model card' });
    expect(link).toHaveAttribute('href', MODEL_CARD_URL);
    expect(MODEL_CARD_URL).toMatch(/docs\/MODEL-CARD\.md$/);
    expect(link).toHaveAttribute('rel', expect.stringContaining('noopener'));
  });
});

describe('App', () => {
  beforeEach(() => {
    FakeXHR.instances = [];
    vi.stubGlobal('XMLHttpRequest', FakeXHR);
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue(
        new Response(JSON.stringify({ status: 'ok', model: MODEL, backend: 'numpy', device: 'cpu', face_detector: 'haar' })),
      ),
    );
    URL.createObjectURL = vi.fn(() => 'blob:preview');
    URL.revokeObjectURL = vi.fn();
  });
  afterEach(() => vi.unstubAllGlobals());

  it('shows the reading guide before any upload', async () => {
    render(<App />);
    expect(screen.getByRole('region', { name: 'How to read this result' })).toBeInTheDocument();
    await waitFor(() => expect(fetch).toHaveBeenCalled());
  });

  it('uploads photos, shows results, records history and clears it', async () => {
    const user = userEvent.setup();
    render(<App />);
    expect(await screen.findByText('Model v0 ready')).toBeInTheDocument();

    await user.upload(screen.getByTestId('file-input'), [file('a.jpg'), file('b.jpg')]);
    expect(screen.getAllByRole('article', { name: 'Sending' })).toHaveLength(2);
    const xhr = FakeXHR.last();
    expect(xhr.url).toBe('/api/predict?crop=true');

    act(() =>
      xhr.respond(
        200,
        response([
          prediction({ filename: 'a.jpg' }),
          fileError({ filename: 'b.jpg', status: 422, error: { code: 'corrupt_image', message: 'The image could not be decoded.' } }),
        ]),
      ),
    );

    expect(await screen.findByRole('article', { name: 'AI-generated' })).toBeInTheDocument();
    expect(screen.getByRole('article', { name: 'Could not check this photo' })).toBeInTheDocument();
    expect(screen.getByTestId('announcer')).toHaveTextContent(
      'Checked 1 photo: 0 look real, 1 look AI-generated: 1 could not be checked.',
    );
    expect(screen.getByText('Test disclaimer.')).toBeInTheDocument();

    const history = screen.getByRole('region', { name: 'Recent checks' });
    await waitFor(() => expect(within(history).getByText('a.jpg')).toBeInTheDocument());
    expect(JSON.parse(localStorage.getItem(HISTORY_KEY) ?? '[]')).toHaveLength(1);

    await user.click(within(history).getByRole('button', { name: 'Clear history' }));
    await user.click(within(history).getByRole('button', { name: 'Clear history' }));
    expect(localStorage.getItem(HISTORY_KEY)).toBeNull();
    expect(within(history).getByText(/Checked photos show up here/)).toBeInTheDocument();
  });

  it('rejects bad files before uploading', async () => {
    const user = userEvent.setup({ applyAccept: false });
    render(<App />);
    await user.upload(screen.getByTestId('file-input'), [file('notes.txt', 'text/plain')]);
    expect(screen.getByRole('alert')).toHaveTextContent('notes.txt: Not a JPEG, PNG or WebP image.');
    expect(FakeXHR.instances).toHaveLength(0);
  });

  it('sends crop=false when face finding is off and fetches a heatmap on demand', async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.click(screen.getByRole('checkbox', { name: 'Find the face first' }));
    await user.upload(screen.getByTestId('file-input'), file('a.jpg'));
    const first = FakeXHR.last();
    expect(first.url).toBe('/api/predict?crop=false');
    act(() => first.respond(200, response([prediction({ filename: 'a.jpg' })])));

    await user.click(await screen.findByRole('button', { name: 'Show heatmap' }));
    const second = FakeXHR.last();
    expect(second).not.toBe(first);
    expect(second.url).toBe('/api/predict?heatmap=true&crop=false');
    act(() => second.respond(200, response([prediction({ filename: 'a.jpg', heatmap_png_b64: 'AAAA' })])));
    expect(await screen.findByAltText(/Heatmap of the regions/)).toHaveAttribute('src', 'data:image/png;base64,AAAA');

    // Hiding and showing again re-uses the cached heatmap.
    await user.click(screen.getByRole('button', { name: 'Hide heatmap' }));
    await user.click(screen.getByRole('button', { name: 'Show heatmap' }));
    expect(FakeXHR.instances).toHaveLength(2);
  });

  it('shows a request-level error and lets the person retry', async () => {
    const user = userEvent.setup();
    render(<App />);
    await user.upload(screen.getByTestId('file-input'), file('a.jpg'));
    act(() => FakeXHR.last().fail());
    expect(await screen.findByRole('alert')).toHaveTextContent('Could not reach the checker.');
    await user.click(screen.getByRole('button', { name: 'Try again' }));
    act(() => FakeXHR.last().respond(200, response([prediction({ filename: 'a.jpg', label: 'real', p_ai: 0.01 })])));
    expect(await screen.findByRole('article', { name: 'Real photo' })).toBeInTheDocument();
  });
});
