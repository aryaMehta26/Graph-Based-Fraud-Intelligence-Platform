import React, { Component, type ErrorInfo, type ReactNode } from 'react'
import ReactDOM from 'react-dom/client'
import App from './App'
import './index.css'

type ErrorBoundaryState = { error: Error | null };

class AppErrorBoundary extends Component<{ children: ReactNode }, ErrorBoundaryState> {
  state: ErrorBoundaryState = { error: null };

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return { error };
  }

  componentDidCatch(error: Error, info: ErrorInfo) {
    console.error('Dashboard render failed', error, info);
  }

  render() {
    if (this.state.error) {
      return <main className="grid min-h-screen place-items-center bg-[#f5f9fd] p-6 text-[#10233d]">
        <section className="w-full max-w-xl rounded-2xl border border-[#dce7f2] bg-white p-6 shadow-sm">
          <p className="text-xs font-extrabold uppercase tracking-[0.16em] text-[#c81e3a]">Dashboard could not load this view</p>
          <h1 className="mt-2 text-2xl font-extrabold">Refresh the case workflow</h1>
          <p className="mt-2 text-sm leading-6 text-[#607590]">The page received an unexpected response. Restart the matching API from the v3-modal-work repository, then refresh this tab.</p>
          <pre className="mt-4 overflow-auto rounded-lg bg-[#f8fbff] p-3 text-xs text-[#607590]">{this.state.error.message}</pre>
          <button type="button" onClick={() => window.location.reload()} className="mt-4 rounded-lg bg-[#0877ff] px-4 py-2 text-sm font-bold text-white">Refresh page</button>
        </section>
      </main>;
    }
    return this.props.children;
  }
}

ReactDOM.createRoot(document.getElementById('root')!).render(
  <React.StrictMode>
    <AppErrorBoundary><App /></AppErrorBoundary>
  </React.StrictMode>,
)
