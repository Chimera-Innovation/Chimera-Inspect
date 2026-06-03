import React from "react";

interface AppErrorBoundaryState {
  error: Error | null;
  info: React.ErrorInfo | null;
}

export default class AppErrorBoundary extends React.Component<React.PropsWithChildren, AppErrorBoundaryState> {
  state: AppErrorBoundaryState = {
    error: null,
    info: null
  };

  static getDerivedStateFromError(error: Error): Partial<AppErrorBoundaryState> {
    return { error };
  }

  componentDidCatch(error: Error, info: React.ErrorInfo) {
    this.setState({ error, info });
    console.error("Chimera Inspect render failure", error, info);
  }

  render() {
    if (!this.state.error) {
      return this.props.children;
    }

    return (
      <div className="mx-auto mt-12 max-w-4xl rounded-3xl border border-rose-500/50 bg-rose-950/40 p-6 text-rose-50 shadow-console">
        <div className="text-xs uppercase tracking-[0.28em] text-rose-200">Frontend render failure</div>
        <h1 className="mt-3 text-2xl font-semibold">Chimera Inspect hit a UI error.</h1>
        <p className="mt-2 text-sm text-rose-100">
          The backend may still be healthy. This card is here so we can see the real frontend exception instead of a blank screen.
        </p>
        <pre className="mt-4 max-h-72 overflow-auto rounded-2xl border border-rose-400/30 bg-slate-950/80 p-4 text-xs text-rose-100">
          {this.state.error.stack || this.state.error.message}
        </pre>
        {this.state.info?.componentStack ? (
          <pre className="mt-3 max-h-48 overflow-auto rounded-2xl border border-rose-400/20 bg-slate-950/60 p-4 text-xs text-rose-100">
            {this.state.info.componentStack}
          </pre>
        ) : null}
      </div>
    );
  }
}

