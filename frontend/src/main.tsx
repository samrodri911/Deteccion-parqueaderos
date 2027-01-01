import { Component, StrictMode, type ReactNode } from 'react';
import { createRoot } from 'react-dom/client';
import './styles/theme.css';
import { App } from './App';

class RootErrorBoundary extends Component<
  { children: ReactNode },
  { error: string | null }
> {
  state: { error: string | null } = { error: null };

  static getDerivedStateFromError(err: Error) {
    return { error: `${err.name}: ${err.message}\n${err.stack ?? ''}` };
  }

  render() {
    if (this.state.error) {
      return (
        <pre style={{ padding: 24, color: '#fca5a5', background: '#090e1a', whiteSpace: 'pre-wrap' }}>
          {this.state.error}
        </pre>
      );
    }
    return this.props.children;
  }
}

window.addEventListener('error', (e) => {
  const el = document.getElementById('root');
  if (el && !el.innerHTML) {
    el.textContent = `ERROR: ${e.message} (${e.filename}:${e.lineno})`;
  }
});

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <RootErrorBoundary>
      <App />
    </RootErrorBoundary>
  </StrictMode>,
);
