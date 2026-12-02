import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity,
  Award,
  BookOpen,
  Bookmark,
  Brain,
  CheckCircle2,
  Code2,
  Cpu,
  FlaskConical,
  FolderGit2,
  Gauge,
  GitBranch,
  Globe,
  HelpCircle,
  Layers,
  LayoutDashboard,
  Library,
  Menu,
  Moon,
  Network,
  PanelRightOpen,
  Play,
  Search,
  Sigma,
  Sliders,
  Sparkles,
  Sun,
  User,
  Workflow,
  X,
} from 'lucide-react';
import { useLab } from '../../context/LabContext';
import { ALL_LESSONS } from '../../data/curriculumIndex';
import { GLOSSARY_ENTRIES } from '../../data/glossaryData';
import { NAV_ITEMS } from '../../data/navItems';
import { AnimationSpeed, ExplanationLevel, NavSectionId, ThemePreference } from '../../types/lab';

const SECTION_ICONS: Record<NavSectionId, React.ReactNode> = {
  dashboard: <LayoutDashboard className="w-4 h-4" />,
  roadmap: <GitBranch className="w-4 h-4" />,
  foundations: <Brain className="w-4 h-4" />,
  rnn: <Workflow className="w-4 h-4" />,
  'intro-lstm': <Sparkles className="w-4 h-4" />,
  architecture: <Cpu className="w-4 h-4" />,
  gates: <Sliders className="w-4 h-4" />,
  'math-lab': <Sigma className="w-4 h-4" />,
  simulator: <Activity className="w-4 h-4" />,
  'forward-prop': <Play className="w-4 h-4" />,
  bptt: <Network className="w-4 h-4" />,
  training: <Gauge className="w-4 h-4" />,
  builder: <Layers className="w-4 h-4" />,
  'coding-lab': <Code2 className="w-4 h-4" />,
  applications: <Globe className="w-4 h-4" />,
  advanced: <FlaskConical className="w-4 h-4" />,
  experiments: <FlaskConical className="w-4 h-4" />,
  assessments: <Award className="w-4 h-4" />,
  projects: <FolderGit2 className="w-4 h-4" />,
  glossary: <BookOpen className="w-4 h-4" />,
  resources: <Library className="w-4 h-4" />,
};

export const AppShell: React.FC<{
  children: React.ReactNode;
  splitPanel?: React.ReactNode;
}> = ({ children, splitPanel }) => {
  const {
    state,
    theme,
    setTheme,
    animationSpeed,
    setAnimationSpeed,
    reduceMotion,
    setReduceMotion,
    splitSimulatorOpen,
    setSplitSimulatorOpen,
    backendHealth,
    navigateTo,
    setExplanationLevel,
    updateUserName,
    resetProgress,
  } = useLab();

  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState('');
  const [searchOpen, setSearchOpen] = useState(false);

  const animDialogRef = useRef<HTMLDialogElement>(null);
  const profileDialogRef = useRef<HTMLDialogElement>(null);
  const helpDialogRef = useRef<HTMLDialogElement>(null);
  const [nameDraft, setNameDraft] = useState(state.userName);

  useEffect(() => {
    setNameDraft(state.userName);
  }, [state.userName]);

  const currentNav = NAV_ITEMS.find((n) => n.id === state.currentSection) || NAV_ITEMS[0];
  const completionPct = Math.round((state.completedLessons.length / ALL_LESSONS.length) * 100);

  // Update document title for accessibility (per Modern Web Guidance)
  useEffect(() => {
    document.title = `${currentNav.label} | LSTM Virtual Lab`;
  }, [currentNav.label]);

  // Global search results across sections, all 47 lessons, and glossary
  const searchResults = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return [];
    const results: Array<{ kind: string; title: string; subtitle: string; section: NavSectionId; lessonId?: string }> = [];

    for (const item of NAV_ITEMS) {
      if (item.label.toLowerCase().includes(q) || item.description.toLowerCase().includes(q)) {
        results.push({ kind: 'Lab / Module', title: item.label, subtitle: item.description, section: item.id });
      }
    }
    for (const lesson of ALL_LESSONS) {
      if (lesson.title.toLowerCase().includes(q) || lesson.conceptIntroduction.toLowerCase().includes(q)) {
        results.push({
          kind: `Lesson`,
          title: lesson.title,
          subtitle: lesson.moduleName,
          section: lesson.moduleId,
          lessonId: lesson.id,
        });
      }
    }
    for (const term of GLOSSARY_ENTRIES) {
      if (term.term.toLowerCase().includes(q) || term.definition.toLowerCase().includes(q)) {
        results.push({
          kind: 'Glossary',
          title: term.term,
          subtitle: term.definition.slice(0, 90) + '...',
          section: 'glossary',
        });
      }
    }
    return results.slice(0, 12);
  }, [searchQuery]);

  const groups: Array<{ name: (typeof NAV_ITEMS)[number]['group']; items: typeof NAV_ITEMS }> = [
    { name: 'Core', items: NAV_ITEMS.filter((i) => i.group === 'Core') },
    { name: 'Curriculum', items: NAV_ITEMS.filter((i) => i.group === 'Curriculum') },
    { name: 'Laboratories', items: NAV_ITEMS.filter((i) => i.group === 'Laboratories') },
    { name: 'Applied & Mastery', items: NAV_ITEMS.filter((i) => i.group === 'Applied & Mastery') },
    { name: 'Reference', items: NAV_ITEMS.filter((i) => i.group === 'Reference') },
  ];

  const SidebarList = ({ onSelect }: { onSelect?: () => void }) => (
    <nav aria-label="Primary Laboratory Navigation" className="py-3 px-2 space-y-4">
      {groups.map((grp) => (
        <div key={grp.name}>
          <div className="px-3 mb-1.5 text-[11px] font-semibold uppercase tracking-wider text-[var(--text-muted)]">
            {grp.name}
          </div>
          <ul className="space-y-0.5 list-none m-0 p-0">
            {grp.items.map((item) => {
              const active = state.currentSection === item.id;
              return (
                <li key={item.id}>
                  <button
                    type="button"
                    onClick={() => {
                      navigateTo(item.id);
                      onSelect?.();
                    }}
                    aria-current={active ? 'page' : undefined}
                    className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-left text-xs font-medium transition-colors ${
                      active
                        ? 'bg-[var(--accent-blue)] text-white shadow-sm'
                        : 'text-[var(--text-secondary)] hover:bg-[var(--bg-elevated)] hover:text-[var(--text-primary)]'
                    }`}
                  >
                    <span className="shrink-0 opacity-90">{SECTION_ICONS[item.id]}</span>
                    <span className="truncate flex-1">{item.order}. {item.label}</span>
                  </button>
                </li>
              );
            })}
          </ul>
        </div>
      ))}
    </nav>
  );

  return (
    <div className="min-h-[100dvh] flex flex-col bg-[var(--bg-canvas)] text-[var(--text-primary)]">
      <a href="#main-workspace" className="skip-link visually-hidden">
        Skip to main workspace
      </a>

      {/* TOP NAVIGATION */}
      <header className="sticky top-0 z-40 lab-glass border-b border-[var(--border-subtle)] px-3 sm:px-5 py-2.5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          {/* Left: Mobile Drawer Trigger + Brand + Current Course/Lesson */}
          <div className="flex items-center gap-2.5 min-w-0">
            <button
              type="button"
              onClick={() => setMobileNavOpen(true)}
              className="lg:hidden p-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-primary)]"
              aria-label="Open navigation menu"
              aria-expanded={mobileNavOpen}
            >
              <Menu className="w-4 h-4" />
            </button>

            <button
              type="button"
              onClick={() => navigateTo('dashboard')}
              className="flex items-center gap-2 text-left rounded-lg px-1.5 py-1 hover:bg-[var(--bg-elevated)]"
            >
              <div className="w-8 h-8 rounded-lg bg-gradient-to-br from-blue-600 to-cyan-500 flex items-center justify-center text-white shadow-sm shrink-0">
                <Cpu className="w-4 h-4" />
              </div>
              <div className="leading-tight">
                <div className="text-sm font-bold tracking-tight">LSTM VIRTUAL LAB</div>
                <div className="text-[10px] text-[var(--text-muted)] hidden sm:block">
                  {currentNav.label}
                </div>
              </div>
            </button>
          </div>

          {/* Center: Global Search */}
          <div className="relative flex-1 max-w-md min-w-[180px] order-last md:order-none w-full md:w-auto">
            <label htmlFor="global-lab-search" className="visually-hidden">
              Search lessons, labs, and glossary
            </label>
            <div className="relative flex items-center">
              <Search className="w-3.5 h-3.5 absolute left-3 text-[var(--text-muted)] pointer-events-none" />
              <input
                id="global-lab-search"
                type="search"
                value={searchQuery}
                onFocus={() => setSearchOpen(true)}
                onChange={(e) => {
                  setSearchQuery(e.target.value);
                  setSearchOpen(true);
                }}
                placeholder="Search 47 lessons, gates, formulas, Python..."
                className="w-full pl-8 pr-3 py-1.5 text-xs rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-primary)] placeholder:text-[var(--text-muted)]"
              />
            </div>
            {searchOpen && searchResults.length > 0 && (
              <div className="absolute left-0 right-0 mt-1.5 lab-card shadow-xl max-h-80 overflow-y-auto z-50 p-1.5">
                <div className="flex justify-between items-center px-2 py-1 text-[10px] text-[var(--text-muted)]">
                  <span>{searchResults.length} matches</span>
                  <button
                    type="button"
                    onClick={() => setSearchOpen(false)}
                    className="text-xs underline hover:text-[var(--text-primary)]"
                  >
                    Close
                  </button>
                </div>
                {searchResults.map((res, idx) => (
                  <button
                    key={idx}
                    type="button"
                    onClick={() => {
                      navigateTo(res.section, res.lessonId);
                      setSearchOpen(false);
                      setSearchQuery('');
                    }}
                    className="w-full text-left px-2.5 py-2 rounded-md hover:bg-[var(--bg-elevated)] flex items-start justify-between gap-2"
                  >
                    <div>
                      <div className="text-xs font-semibold">{res.title}</div>
                      <div className="text-[11px] text-[var(--text-muted)]">{res.subtitle}</div>
                    </div>
                    <span className="text-[10px] px-1.5 py-0.5 rounded bg-[var(--bg-subtle)] text-[var(--accent-cyan)] shrink-0">
                      {res.kind}
                    </span>
                  </button>
                ))}
              </div>
            )}
          </div>

          {/* Right Controls: Level Switcher, Progress, Split View, Theme, Animation, Profile, Help */}
          <div className="flex items-center gap-1.5 sm:gap-2">
            {/* Explanation Level Switcher */}
            <div className="hidden xl:flex items-center rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] p-0.5 text-[11px]" role="group" aria-label="Explanation Depth">
              {(['beginner', 'intermediate', 'advanced'] as ExplanationLevel[]).map((lvl) => (
                <button
                  key={lvl}
                  type="button"
                  onClick={() => setExplanationLevel(lvl)}
                  aria-pressed={state.explanationLevel === lvl}
                  className={`px-2 py-1 rounded-md capitalize font-medium ${
                    state.explanationLevel === lvl
                      ? 'bg-[var(--accent-blue)] text-white'
                      : 'text-[var(--text-secondary)] hover:text-[var(--text-primary)]'
                  }`}
                >
                  {lvl}
                </button>
              ))}
            </div>

            {/* Split-View Toggle on Wide Screens */}
            {state.currentSection !== 'simulator' && (
              <button
                type="button"
                onClick={() => setSplitSimulatorOpen(!splitSimulatorOpen)}
                aria-pressed={splitSimulatorOpen}
                className={`hidden xl:inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-medium border ${
                  splitSimulatorOpen
                    ? 'border-[var(--accent-cyan)] bg-[var(--glow-cyan)] text-[var(--accent-cyan)]'
                    : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-secondary)]'
                }`}
                title="Toggle Side-by-Side Live Simulator"
              >
                <PanelRightOpen className="w-3.5 h-3.5" />
                <span>Side Simulator</span>
              </button>
            )}

            {/* Progress Indicator */}
            <button
              type="button"
              onClick={() => navigateTo('dashboard')}
              className="hidden sm:inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-xs"
              title="Course completion progress"
            >
              <CheckCircle2 className="w-3.5 h-3.5 text-[var(--accent-green)]" />
              <span className="font-semibold">{completionPct}%</span>
            </button>

            {/* Backend Status Pill */}
            <span
              className={`hidden md:inline-flex items-center gap-1 px-2 py-1 rounded-full text-[10px] font-medium border ${
                backendHealth.online
                  ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-400'
                  : 'border-amber-500/40 bg-amber-500/10 text-amber-400'
              }`}
              title={
                backendHealth.online
                  ? `FastAPI + PyTorch ${backendHealth.engines?.torch} connected`
                  : 'FastAPI backend offline — using client-side numerical & training engines'
              }
            >
              <span className={`w-1.5 h-1.5 rounded-full ${backendHealth.online ? 'bg-emerald-400' : 'bg-amber-400'}`} />
              {backendHealth.online ? 'PyTorch API' : 'Local Engine'}
            </span>

            {/* Theme Switcher */}
            <button
              type="button"
              onClick={() => setTheme(theme === 'dark' ? 'light' : 'dark')}
              className="p-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-primary)] hover:border-[var(--border-strong)]"
              aria-label={`Switch to ${theme === 'dark' ? 'light' : 'dark'} theme`}
            >
              {theme === 'dark' ? <Sun className="w-4 h-4 text-amber-400" /> : <Moon className="w-4 h-4 text-blue-600" />}
            </button>

            {/* Animation Settings */}
            <button
              type="button"
              onClick={() => animDialogRef.current?.showModal()}
              className="p-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-primary)] hover:border-[var(--border-strong)]"
              aria-label="Animation and accessibility settings"
            >
              <Sliders className="w-4 h-4" />
            </button>

            {/* User Profile */}
            <button
              type="button"
              onClick={() => profileDialogRef.current?.showModal()}
              className="p-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-primary)] hover:border-[var(--border-strong)]"
              aria-label="User profile and mastery"
            >
              <User className="w-4 h-4" />
            </button>

            {/* Help & Docs */}
            <button
              type="button"
              onClick={() => helpDialogRef.current?.showModal()}
              className="p-2 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-primary)] hover:border-[var(--border-strong)]"
              aria-label="Help and documentation"
            >
              <HelpCircle className="w-4 h-4" />
            </button>
          </div>
        </div>
      </header>

      {/* BODY: SIDEBAR + MAIN WORKSPACE (+ OPTIONAL SIDE SIMULATOR) */}
      <div className="flex-1 flex min-h-0">
        {/* Desktop Left Sidebar */}
        <aside
          aria-label="Course and Laboratory Sidebar"
          className="hidden lg:block w-68 shrink-0 border-r border-[var(--border-subtle)] bg-[var(--bg-surface)] overflow-y-auto max-h-[calc(100dvh-3.5rem)] sticky top-[3.5rem]"
        >
          <SidebarList />
        </aside>

        {/* Mobile Slide-Over Drawer */}
        {mobileNavOpen && (
          <div className="fixed inset-0 z-50 lg:hidden flex">
            <div
              className="fixed inset-0 bg-black/60 backdrop-blur-xs"
              onClick={() => setMobileNavOpen(false)}
              aria-hidden="true"
            />
            <div
              role="dialog"
              aria-modal="true"
              aria-label="Mobile Navigation Drawer"
              className="relative z-10 w-72 max-w-[82vw] h-full bg-[var(--bg-surface)] border-r border-[var(--border-subtle)] overflow-y-auto"
            >
              <div className="flex items-center justify-between px-4 py-3 border-b border-[var(--border-subtle)]">
                <span className="font-bold text-sm">LSTM Virtual Lab</span>
                <button
                  type="button"
                  onClick={() => setMobileNavOpen(false)}
                  className="p-1.5 rounded-lg hover:bg-[var(--bg-elevated)]"
                  aria-label="Close navigation menu"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
              <SidebarList onSelect={() => setMobileNavOpen(false)} />
            </div>
          </div>
        )}

        {/* Main Content + Optional Split Simulator */}
        <main id="main-workspace" className="flex-1 min-w-0 flex flex-col xl:flex-row">
          <div className="flex-1 min-w-0 p-4 sm:p-6 max-w-full overflow-x-hidden">
            {children}
          </div>
          {splitSimulatorOpen && splitPanel && (
            <aside
              aria-label="Side-by-Side Live LSTM Simulator"
              className="xl:w-[460px] shrink-0 border-t xl:border-t-0 xl:border-l border-[var(--border-subtle)] bg-[var(--bg-surface)] p-4 overflow-y-auto xl:max-h-[calc(100dvh-3.5rem)] xl:sticky xl:top-[3.5rem]"
            >
              {splitPanel}
            </aside>
          )}
        </main>
      </div>

      {/* Native <dialog> Modals */}
      <dialog ref={animDialogRef} aria-labelledby="anim-dialog-title">
        <div className="p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-[var(--border-subtle)] pb-3">
            <h1 id="anim-dialog-title" className="text-base font-bold">
              Animation, Theme & Display Settings
            </h1>
            <button
              type="button"
              onClick={() => animDialogRef.current?.close()}
              className="p-1.5 rounded-lg hover:bg-[var(--bg-elevated)]"
              aria-label="Close settings"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          <div className="space-y-4 text-sm">
            <div>
              <div className="font-semibold mb-1.5">Theme Preference</div>
              <div className="flex gap-2">
                {(['dark', 'light', 'system'] as ThemePreference[]).map((t) => (
                  <button
                    key={t}
                    type="button"
                    onClick={() => setTheme(t)}
                    className={`px-3 py-1.5 rounded-lg capitalize text-xs font-medium border ${
                      theme === t
                        ? 'bg-[var(--accent-blue)] text-white border-transparent'
                        : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]'
                    }`}
                  >
                    {t}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="font-semibold mb-1.5">Explanation Level (Preserves Current Lesson)</div>
              <div className="flex gap-2">
                {(['beginner', 'intermediate', 'advanced'] as ExplanationLevel[]).map((lvl) => (
                  <button
                    key={lvl}
                    type="button"
                    onClick={() => setExplanationLevel(lvl)}
                    className={`px-3 py-1.5 rounded-lg capitalize text-xs font-medium border ${
                      state.explanationLevel === lvl
                        ? 'bg-[var(--accent-blue)] text-white border-transparent'
                        : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]'
                    }`}
                  >
                    {lvl}
                  </button>
                ))}
              </div>
            </div>

            <div>
              <div className="font-semibold mb-1.5">Default Simulation Speed</div>
              <div className="flex gap-2">
                {(['slow', 'normal', 'fast'] as AnimationSpeed[]).map((spd) => (
                  <button
                    key={spd}
                    type="button"
                    onClick={() => setAnimationSpeed(spd)}
                    className={`px-3 py-1.5 rounded-lg capitalize text-xs font-medium border ${
                      animationSpeed === spd
                        ? 'bg-[var(--accent-cyan)] text-slate-950 border-transparent'
                        : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)]'
                    }`}
                  >
                    {spd}
                  </button>
                ))}
              </div>
            </div>

            <label className="flex items-center gap-2.5 cursor-pointer pt-1">
              <input
                type="checkbox"
                checked={reduceMotion}
                onChange={(e) => setReduceMotion(e.target.checked)}
                className="w-4 h-4"
              />
              <span className="text-xs">
                Enable Reduced-Motion Mode (minimizes particle motion while preserving numerical updates)
              </span>
            </label>
          </div>
        </div>
      </dialog>

      <dialog ref={profileDialogRef} aria-labelledby="profile-dialog-title">
        <div className="p-5 space-y-4">
          <div className="flex items-center justify-between border-b border-[var(--border-subtle)] pb-3">
            <h1 id="profile-dialog-title" className="text-base font-bold">
              Learner Profile & Progress
            </h1>
            <button
              type="button"
              onClick={() => profileDialogRef.current?.close()}
              className="p-1.5 rounded-lg hover:bg-[var(--bg-elevated)]"
              aria-label="Close profile"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
          <div className="space-y-3 text-xs">
            <div>
              <label htmlFor="learner-name-input" className="block font-semibold mb-1">
                Display Name (appears on Certificates)
              </label>
              <div className="flex gap-2">
                <input
                  id="learner-name-input"
                  value={nameDraft}
                  onChange={(e) => setNameDraft(e.target.value)}
                  className="flex-1 px-3 py-1.5 rounded-lg border border-[var(--border-subtle)] bg-[var(--bg-elevated)]"
                />
                <button
                  type="button"
                  onClick={() => updateUserName(nameDraft)}
                  className="px-3 py-1.5 rounded-lg bg-[var(--accent-blue)] text-white font-semibold"
                >
                  Save
                </button>
              </div>
            </div>
            <div className="grid grid-cols-3 gap-2 pt-2">
              <div className="lab-elevated p-3">
                <div className="text-[var(--text-muted)]">Lessons Done</div>
                <div className="text-lg font-bold">{state.completedLessons.length}/{ALL_LESSONS.length}</div>
              </div>
              <div className="lab-elevated p-3">
                <div className="text-[var(--text-muted)]">Experiments</div>
                <div className="text-lg font-bold">{state.completedExperiments.length}/12</div>
              </div>
              <div className="lab-elevated p-3">
                <div className="text-[var(--text-muted)]">Bookmarks</div>
                <div className="text-lg font-bold flex items-center gap-1">
                  <Bookmark className="w-3.5 h-3.5 text-amber-400" />
                  {state.bookmarks.length}
                </div>
              </div>
            </div>
            <div className="pt-3 border-t border-[var(--border-subtle)] flex justify-between items-center">
              <span className="text-[var(--text-muted)]">Stored locally + synced to SQLite when API is online.</span>
              <button
                type="button"
                onClick={() => {
                  resetProgress();
                  profileDialogRef.current?.close();
                }}
                className="px-3 py-1.5 rounded-lg border border-rose-500/40 text-rose-400 hover:bg-rose-500/10"
              >
                Reset Progress
              </button>
            </div>
          </div>
        </div>
      </dialog>

      <dialog ref={helpDialogRef} aria-labelledby="help-dialog-title">
        <div className="p-5 space-y-3">
          <div className="flex items-center justify-between border-b border-[var(--border-subtle)] pb-3">
            <h1 id="help-dialog-title" className="text-base font-bold">
              LSTM Virtual Lab — Quick Guide
            </h1>
            <button
              type="button"
              onClick={() => helpDialogRef.current?.close()}
              className="p-1.5 rounded-lg hover:bg-[var(--bg-elevated)]"
              aria-label="Close help"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
          <div className="space-y-2.5 text-xs text-[var(--text-secondary)] leading-relaxed">
            <p>
              <strong>Mathematical Convention:</strong> Every simulator, diagram, equation sheet, and Python exercise uses{' '}
              <code>z_t = [h_(t-1); x_t]</code>, <code>C_t = f_t ⊙ C_(t-1) + i_t ⊙ C_tilde</code>, and{' '}
              <code>h_t = o_t ⊙ tanh(C_t)</code>.
            </p>
            <p>
              <strong>Explanation Depth:</strong> Switch freely between <em>Beginner</em>, <em>Intermediate</em>, and{' '}
              <em>Advanced</em> in the top bar without losing your current lesson or lab state.
            </p>
            <p>
              <strong>Execution Engines:</strong> When the FastAPI backend is running on port 8000, the Training Lab, Applications,
              and Coding Lab execute real PyTorch / NumPy / scikit-learn code. If offline, client-side TypeScript numerical engines
              power the simulators and clearly label preview outputs.
            </p>
            <p>
              <strong>Side-by-Side Workspace:</strong> Click <em>Side Simulator</em> in the top bar on wide screens to manipulate
              live gate equations right beside any lesson.
            </p>
          </div>
        </div>
      </dialog>
    </div>
  );
};
