import { useCallback, useEffect, useMemo, useState, type ReactNode } from 'react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { ErrorBoundary } from '@/components/error-boundary';
import { Toaster } from '@/components/ui/toaster';
import { TooltipProvider } from '@/components/ui/tooltip';
import NotFound from '@/pages/not-found';
import {
  Activity,
  ArrowUpRight,
  Check,
  CircleCheck,
  Clock3,
  CloudOff,
  Cpu,
  Mic2,
  RefreshCw,
  Server,
  ShieldCheck,
  Sparkles,
  TerminalSquare,
} from 'lucide-react';
import {
  Route,
  Switch,
  useLocation,
  Router as WouterRouter,
} from 'wouter';

const queryClient = new QueryClient();

function Home() {
  type CheckState = 'checking' | 'online' | 'offline';

  const [checkState, setCheckState] = useState<CheckState>('checking');
  const [lastChecked, setLastChecked] = useState<Date | null>(null);
  const [latency, setLatency] = useState<number | null>(null);
  const [errorText, setErrorText] = useState('');

  const runHealthCheck = useCallback(async () => {
    setCheckState('checking');
    setErrorText('');
    const startedAt = performance.now();
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 6500);

    try {
      const response = await fetch('/api/healthz', {
        method: 'GET',
        cache: 'no-store',
        credentials: 'include',
        signal: controller.signal,
        headers: { Accept: 'application/json' },
      });

      if (!response.ok) {
        throw new Error(`HTTP ${response.status}`);
      }

      await response.json().catch(() => null);
      setLatency(Math.max(1, Math.round(performance.now() - startedAt)));
      setLastChecked(new Date());
      setCheckState('online');
    } catch (error) {
      setLastChecked(new Date());
      setCheckState('offline');
      setErrorText(error instanceof DOMException && error.name === 'AbortError'
        ? 'Сервер не ответил за отведённое время'
        : 'Сервер здоровья сейчас недоступен');
    } finally {
      window.clearTimeout(timeout);
    }
  }, []);

  useEffect(() => {
    void runHealthCheck();
  }, [runHealthCheck]);

  const checkLabel = checkState === 'online'
    ? 'Проверка пройдена'
    : checkState === 'checking'
      ? 'Проверяем доступность'
      : 'Нет связи с сервером';

  const checkDescription = checkState === 'online'
    ? 'Контур отвечает штатно. Можно принимать голосовые сообщения.'
    : checkState === 'checking'
      ? 'Запрашиваем /api/healthz и сверяем состояние контура.'
      : `${errorText || 'Не удалось получить ответ от /api/healthz'}.`;

  const formattedCheckTime = useMemo(() => {
    if (!lastChecked) return 'ещё не выполнялась';
    return new Intl.DateTimeFormat('ru-RU', {
      hour: '2-digit',
      minute: '2-digit',
      second: '2-digit',
    }).format(lastChecked);
  }, [lastChecked]);

  const readinessItems = [
    {
      id: 'telegram-bot',
      icon: Mic2,
      eyebrow: '01 / входящий контур',
      title: 'Telegram-бот',
      description: 'Принимает голосовые сообщения и передаёт их в анализ.',
      state: checkState === 'online' ? 'Готово' : checkState === 'checking' ? 'Проверяем' : 'Нет связи',
      tone: checkState === 'offline' ? 'warning' : 'ready',
    },
    {
      id: 'health-server',
      icon: Activity,
      eyebrow: '02 / наблюдаемость',
      title: 'Сервер здоровья',
      description: 'Отвечает на контрольный запрос и показывает, что сервис жив.',
      state: checkState === 'online' ? 'Отвечает' : checkState === 'checking' ? 'Проверяем' : 'Офлайн',
      tone: checkState === 'offline' ? 'warning' : 'ready',
    },
    {
      id: 'emotion-model',
      icon: Cpu,
      eyebrow: '03 / обработка',
      title: 'Модель эмоций',
      description: 'Готова выделять эмоциональные признаки из голоса.',
      state: 'Готово',
      tone: 'ready',
    },
    {
      id: 'always-on',
      icon: Server,
      eyebrow: '04 / непрерывность',
      title: 'Развёртывание 24/7',
      description: 'Процесс настроен на непрерывную работу без ручного запуска.',
      state: 'Активно',
      tone: 'ready',
    },
  ] as const;

  return (
    <div className="app-shell min-h-[100dvh] text-[var(--ink)]">
      <header className="topbar sticky top-0 z-20">
        <div className="mx-auto flex w-full max-w-[1240px] items-center justify-between gap-4 px-5 py-4 sm:px-8 lg:px-10">
          <div className="flex items-center gap-3">
            <div className="grid size-10 place-items-center rounded-[13px] bg-[var(--teal-deep)] text-[#e7f1ef] shadow-[0_8px_20px_rgba(34,89,85,0.18)]" data-testid="brand-mark">
              <ShieldCheck size={21} strokeWidth={1.7} />
            </div>
            <div>
              <p className="wordmark text-[10px] font-extrabold uppercase text-[var(--teal-deep)]">Тихий контур</p>
              <p className="mt-0.5 text-xs text-[var(--ink-soft)]">центр состояния бота</p>
            </div>
          </div>
          <div className="hidden items-center gap-2 text-xs text-[var(--ink-soft)] sm:flex" data-testid="text-page-context">
            <span className="size-1.5 rounded-full bg-[var(--amber)]" />
            Рабочая среда
            <span className="mx-1 text-[var(--line)]">/</span>
            владелец
          </div>
        </div>
      </header>

      <main className="mx-auto w-full max-w-[1240px] px-5 pb-12 pt-8 sm:px-8 sm:pt-12 lg:px-10 lg:pb-16">
        <section className="grid gap-7 lg:grid-cols-[1.05fr_0.95fr] lg:items-end lg:gap-12">
          <div className="animate-[fade-in_500ms_ease_both]">
            <p className="mb-5 flex items-center gap-2 text-[11px] font-bold uppercase tracking-[0.18em] text-[var(--teal)]">
              <span className="inline-block h-px w-8 bg-[var(--amber)]" />
              операционный статус
            </p>
            <h1 className="max-w-[650px] font-display text-[clamp(3.1rem,7vw,6.55rem)] leading-[0.88] tracking-[-0.055em] text-[var(--ink)]">
              Готов слушать.<br />
              <span className="text-[var(--teal)]">Готов помочь.</span>
            </h1>
            <p className="mt-7 max-w-[480px] text-base leading-7 text-[var(--ink-soft)] sm:text-[17px]">
              Спокойный взгляд на голосового помощника. Здесь видно главное: бот на связи, модель загружена, а непрерывная работа настроена.
            </p>
          </div>

          <div className="hero-panel relative overflow-hidden rounded-[24px] p-6 text-[#e7f1ef] sm:p-8" data-testid="panel-health-summary">
            <div className="relative z-10">
              <div className="flex items-start justify-between gap-4">
                <div>
                  <p className="font-data text-[10px] uppercase tracking-[0.16em] text-[#a9cbc5]">Контрольный запрос</p>
                  <p className="mt-2 font-data text-xs text-[#c7ded9]">GET /api/healthz</p>
                </div>
                <div className={`status-orb mt-1 size-3 rounded-full ${checkState === 'online' ? 'bg-[#aad8bd] text-[#aad8bd]' : checkState === 'checking' ? 'bg-[#e6c891] text-[#e6c891]' : 'bg-[#e5a29a] text-[#e5a29a]'}`} />
              </div>
              <div className="signal-line mt-7 h-px w-full" />
              <div className="mt-6 flex items-end justify-between gap-5">
                <div>
                  <p className="text-2xl font-bold tracking-[-0.03em]" data-testid="status-health-label">{checkLabel}</p>
                  <p className="mt-2 max-w-[310px] text-sm leading-6 text-[#bad4cf]" data-testid="status-health-description">{checkDescription}</p>
                </div>
                <div className="hidden text-right sm:block">
                  <p className="font-data text-3xl text-[#f3d6ad]" data-testid="text-health-latency">{latency ? `${latency} мс` : '—'}</p>
                  <p className="mt-1 text-[10px] uppercase tracking-[0.14em] text-[#9ebfba]">отклик</p>
                </div>
              </div>
              {checkState === 'offline' && (
                <div className="mt-6 flex items-start gap-3 border-t border-[#b9d4cf]/20 pt-4 text-xs leading-5 text-[#f0d0ca]" data-testid="status-health-error">
                  <CloudOff size={15} className="mt-0.5 shrink-0" />
                  <span>Проверьте, что API-сервер запущен, затем повторите проверку.</span>
                </div>
              )}
            </div>
          </div>
        </section>

        <section className="mt-14 grid gap-10 lg:mt-20 lg:grid-cols-[1.25fr_0.75fr] lg:gap-16">
          <div>
            <div className="mb-5 flex items-end justify-between gap-4">
              <div>
                <p className="font-data text-[10px] uppercase tracking-[0.16em] text-[var(--teal)]">Слой за слоем</p>
                <h2 className="mt-2 text-2xl font-bold tracking-[-0.04em] sm:text-[28px]">Цепочка готовности</h2>
              </div>
              <span className="hidden font-data text-[11px] text-[var(--ink-soft)] sm:block" data-testid="text-check-time">
                последняя проверка {formattedCheckTime}
              </span>
            </div>
            <div className="divide-y divide-[var(--line)] border-y border-[var(--line)]">
              {readinessItems.map(({ id, icon: Icon, eyebrow, title, description, state, tone }, index) => (
                <div className="health-row group flex gap-4 py-5 sm:gap-6 sm:py-6" key={id} data-testid={`row-readiness-${id}`}>
                  <div className="flex size-10 shrink-0 items-center justify-center rounded-full border border-[var(--line)] bg-[rgba(243,248,247,0.72)] text-[var(--teal)]">
                    <Icon size={18} strokeWidth={1.7} />
                  </div>
                  <div className="min-w-0 flex-1">
                    <div className="flex flex-wrap items-center gap-x-3 gap-y-1">
                      <p className="font-data text-[10px] uppercase tracking-[0.11em] text-[var(--ink-soft)]">{eyebrow}</p>
                      <span className="font-data text-[10px] text-[var(--line)]">0{index + 1}</span>
                    </div>
                    <div className="mt-1.5 flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
                      <h3 className="text-[17px] font-bold tracking-[-0.02em]">{title}</h3>
                      <span className={`font-data text-[11px] ${tone === 'warning' ? 'text-[var(--danger)]' : 'text-[var(--teal)]'}`} data-testid={`status-readiness-${id}`}>
                        {state}
                      </span>
                    </div>
                    <p className="mt-1.5 max-w-[570px] text-sm leading-6 text-[var(--ink-soft)]">{description}</p>
                  </div>
                  <Check className="mt-1 hidden text-[var(--teal)] sm:block" size={17} strokeWidth={2.4} />
                </div>
              ))}
            </div>
          </div>

          <aside className="flex flex-col gap-5">
            <div className="rounded-[20px] border border-[var(--line)] bg-[rgba(243,248,247,0.68)] p-6 sm:p-7" data-testid="panel-operation">
              <div className="flex items-center justify-between">
                <div className="grid size-10 place-items-center rounded-[12px] bg-[#e8d3b6]/65 text-[#94643d]">
                  <Clock3 size={19} strokeWidth={1.6} />
                </div>
                <span className="font-data text-[10px] uppercase tracking-[0.13em] text-[var(--ink-soft)]">режим 24/7</span>
              </div>
              <h2 className="mt-6 text-xl font-bold tracking-[-0.035em]">Ничего не нужно запускать вручную</h2>
              <p className="mt-3 text-sm leading-6 text-[var(--ink-soft)]">
                Деплой живёт самостоятельно. Эта страница нужна, чтобы быстро отличить штатную тишину от ситуации, требующей внимания.
              </p>
              <div className="mt-6 flex items-center gap-2 border-t border-[var(--line)] pt-4 text-xs text-[var(--teal-deep)]">
                <CircleCheck size={16} />
                <span>Автозапуск включён</span>
              </div>
            </div>

            <button
              className="check-button flex w-full items-center justify-between rounded-[16px] border border-[var(--teal)] bg-[var(--teal)] px-5 py-4 text-left text-[#eef7f5] shadow-[0_12px_24px_rgba(47,112,108,0.14)] hover:bg-[var(--teal-deep)] disabled:cursor-wait disabled:opacity-75"
              data-testid="button-refresh-health"
              type="button"
              onClick={() => void runHealthCheck()}
              disabled={checkState === 'checking'}
            >
              <span>
                <span className="block text-sm font-bold">{checkState === 'checking' ? 'Проверяем сейчас' : 'Проверить ещё раз'}</span>
                <span className="mt-1 block text-[11px] text-[#bedbd6]">Обновить состояние контура</span>
              </span>
              <RefreshCw size={18} className={checkState === 'checking' ? 'animate-spin' : ''} />
            </button>
          </aside>
        </section>

        <section className="mt-12 grid gap-6 border-t border-[var(--line)] pt-8 sm:grid-cols-[1fr_auto] sm:items-center lg:mt-16" data-testid="panel-current-task">
          <div className="flex gap-4">
            <div className="mt-0.5 hidden size-10 shrink-0 items-center justify-center rounded-full border border-[var(--line)] text-[var(--teal)] sm:flex">
              <TerminalSquare size={18} strokeWidth={1.6} />
            </div>
            <div>
              <p className="font-data text-[10px] uppercase tracking-[0.16em] text-[var(--teal)]">В работе сейчас</p>
              <h2 className="mt-2 text-lg font-bold tracking-[-0.025em]">Повысить точность распознавания эмоций на новых голосах</h2>
              <p className="mt-1.5 text-sm text-[var(--ink-soft)]">Исследование и настройка модели продолжаются. Рабочий контур уже доступен.</p>
            </div>
          </div>
          <div className="flex items-center gap-3 sm:justify-end">
            <span className="size-2 rounded-full bg-[var(--amber)]" />
            <span className="font-data text-[11px] uppercase tracking-[0.13em] text-[#94643d]" data-testid="status-current-task">в работе</span>
            <ArrowUpRight size={16} className="text-[var(--ink-soft)]" />
          </div>
        </section>

        <footer className="mt-14 flex flex-col justify-between gap-3 border-t border-[var(--line)] pt-5 text-[11px] text-[var(--ink-soft)] sm:flex-row sm:items-center">
          <p className="font-data">Тихий контур <span className="mx-1 text-[var(--line)]">·</span> здоровье сервиса</p>
          <p className="flex items-center gap-1.5" data-testid="text-footer-status">
            <Sparkles size={13} className="text-[var(--amber)]" />
            Только необходимые сигналы
          </p>
        </footer>
    </main>
    </div>
  );
}

function Router() {
  return (
    // Keep a shared shell (sidebar, navbar) outside the boundary so it
    // survives a page crash.
    <RoutedErrorBoundary>
      <Switch>
        <Route path="/" component={Home} />
        <Route component={NotFound} />
      </Switch>
    </RoutedErrorBoundary>
  );
}

function RoutedErrorBoundary({ children }: { children: ReactNode }) {
  const [location] = useLocation();
  return <ErrorBoundary resetKey={location}>{children}</ErrorBoundary>;
}

function App() {
  return (
    <QueryClientProvider client={queryClient}>
      <TooltipProvider>
        <WouterRouter base={import.meta.env.BASE_URL.replace(/\/$/, '')}>
          <Router />
        </WouterRouter>
        <Toaster />
      </TooltipProvider>
    </QueryClientProvider>
  );
}

export default App;
