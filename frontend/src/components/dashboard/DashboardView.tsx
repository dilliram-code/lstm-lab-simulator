import React from 'react';
import {
  ArrowRight,
  Award,
  BookOpen,
  CheckCircle2,
  Clock,
  Flame,
  FlaskConical,
  Play,
  Sparkles,
  Target,
} from 'lucide-react';
import { useLab } from '../../context/LabContext';
import { ALL_LESSONS, getRecommendedLesson, LESSON_MAP } from '../../data/curriculumIndex';
import { ROADMAP_NODES } from '../../data/navItems';

export const DashboardView: React.FC = () => {
  const { state, navigateTo } = useLab();

  const totalLessons = ALL_LESSONS.length;
  const completedCount = state.completedLessons.length;
  const pendingCount = totalLessons - completedCount;
  const completionPct = Math.round((completedCount / totalLessons) * 100);

  const byDiff = (diff: 'beginner' | 'intermediate' | 'advanced') => {
    const subset = ALL_LESSONS.filter((l) => l.difficulty === diff);
    const done = subset.filter((l) => state.completedLessons.includes(l.id)).length;
    return { done, total: subset.length, pct: subset.length ? Math.round((done / subset.length) * 100) : 0 };
  };

  const beg = byDiff('beginner');
  const mid = byDiff('intermediate');
  const adv = byDiff('advanced');

  const quizEntries = Object.values(state.assessmentScores);
  const quizAvg =
    quizEntries.length > 0
      ? Math.round(
          (quizEntries.reduce((acc, q) => acc + q.score / Math.max(1, q.total), 0) / quizEntries.length) * 100
        )
      : 0;

  const rec = getRecommendedLesson({
    completedLessons: state.completedLessons,
    conceptMastery: state.conceptMastery,
    completedChecks: state.completedChecks,
  });

  const lastVisitedLesson = LESSON_MAP[state.currentLessonId] || ALL_LESSONS[0];
  const mins = Math.floor(state.totalLearningSeconds / 60);

  return (
    <div className="space-y-6">
      {/* Hero Banner with Continue Learning */}
      <section className="lab-card p-6 bg-gradient-to-br from-blue-950/60 via-[var(--bg-surface)] to-cyan-950/40 border-[var(--border-strong)]">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-5">
          <div className="space-y-2 max-w-2xl">
            <div className="inline-flex items-center gap-1.5 text-xs font-semibold px-2.5 py-1 rounded-full bg-[var(--glow-cyan)] text-[var(--accent-cyan)]">
              <Sparkles className="w-3.5 h-3.5" />
              <span>Understand · Visualize · Experiment · Calculate · Build · Master</span>
            </div>
            <h1 className="text-2xl sm:text-3xl font-bold tracking-tight">
              Welcome back, {state.userName}
            </h1>
            <p className="text-sm text-[var(--text-secondary)]">
              Explore every internal gate, inspect real floating-point matrix math, simulate 12-stage information flow,
              train PyTorch models, and build end-to-end LSTM applications.
            </p>
          </div>

          <div className="flex flex-wrap gap-3 shrink-0">
            <button
              type="button"
              onClick={() => navigateTo(lastVisitedLesson.moduleId, lastVisitedLesson.id)}
              className="inline-flex items-center gap-2 px-5 py-3 rounded-xl bg-[var(--accent-blue)] hover:brightness-110 text-white font-semibold text-sm shadow-lg"
            >
              <Play className="w-4 h-4 fill-current" />
              <span>Continue Learning: {lastVisitedLesson.title}</span>
            </button>
            <button
              type="button"
              onClick={() => navigateTo('simulator')}
              className="inline-flex items-center gap-2 px-4 py-3 rounded-xl border border-[var(--border-strong)] bg-[var(--bg-elevated)] hover:border-[var(--accent-cyan)] text-sm font-semibold"
            >
              <span>Launch Live Simulator</span>
              <ArrowRight className="w-4 h-4" />
            </button>
          </div>
        </div>
      </section>

      {/* Key Metrics Grid */}
      <section aria-label="Learning Overview Metrics" className="grid grid-cols-2 md:grid-cols-3 xl:grid-cols-6 gap-3">
        <div className="lab-card p-4">
          <div className="flex items-center justify-between text-xs text-[var(--text-muted)]">
            <span>Course Completion</span>
            <CheckCircle2 className="w-4 h-4 text-[var(--accent-green)]" />
          </div>
          <div className="text-2xl font-bold mt-1">{completionPct}%</div>
          <div className="text-[11px] text-[var(--text-secondary)]">{completedCount} of {totalLessons} lessons</div>
        </div>

        <div className="lab-card p-4">
          <div className="flex items-center justify-between text-xs text-[var(--text-muted)]">
            <span>Pending Lessons</span>
            <BookOpen className="w-4 h-4 text-[var(--accent-blue)]" />
          </div>
          <div className="text-2xl font-bold mt-1">{pendingCount}</div>
          <div className="text-[11px] text-[var(--text-secondary)]">Across 4 core modules</div>
        </div>

        <div className="lab-card p-4">
          <div className="flex items-center justify-between text-xs text-[var(--text-muted)]">
            <span>Quiz Performance</span>
            <Target className="w-4 h-4 text-[var(--accent-violet)]" />
          </div>
          <div className="text-2xl font-bold mt-1">{quizEntries.length ? `${quizAvg}%` : '—'}</div>
          <div className="text-[11px] text-[var(--text-secondary)]">{quizEntries.length} tiers attempted</div>
        </div>

        <div className="lab-card p-4">
          <div className="flex items-center justify-between text-xs text-[var(--text-muted)]">
            <span>Experiments</span>
            <FlaskConical className="w-4 h-4 text-[var(--accent-cyan)]" />
          </div>
          <div className="text-2xl font-bold mt-1">{state.completedExperiments.length}/12</div>
          <div className="text-[11px] text-[var(--text-secondary)]">{state.savedExperimentRuns.length} saved runs</div>
        </div>

        <div className="lab-card p-4">
          <div className="flex items-center justify-between text-xs text-[var(--text-muted)]">
            <span>Learning Time</span>
            <Clock className="w-4 h-4 text-amber-400" />
          </div>
          <div className="text-2xl font-bold mt-1">{mins}m</div>
          <div className="text-[11px] text-[var(--text-secondary)]">Active lab session</div>
        </div>

        <div className="lab-card p-4">
          <div className="flex items-center justify-between text-xs text-[var(--text-muted)]">
            <span>Learning Streak</span>
            <Flame className="w-4 h-4 text-orange-400" />
          </div>
          <div className="text-2xl font-bold mt-1">{state.streakDays}d</div>
          <div className="text-[11px] text-[var(--text-secondary)]">{state.achievements.length} badges earned</div>
        </div>
      </section>

      {/* Progress by Difficulty & Intelligent Recommendation */}
      <div className="grid grid-cols-1 lg:grid-cols-3 gap-5">
        <div className="lab-card p-5 space-y-4">
          <h2 className="text-base font-bold">Progress by Explanation Tier</h2>
          {[
            { label: 'Beginner Track', data: beg, color: 'bg-emerald-500' },
            { label: 'Intermediate Track', data: mid, color: 'bg-blue-500' },
            { label: 'Advanced Track', data: adv, color: 'bg-violet-500' },
          ].map((row) => (
            <div key={row.label} className="space-y-1">
              <div className="flex justify-between text-xs">
                <span className="font-medium">{row.label}</span>
                <span className="text-[var(--text-muted)]">
                  {row.data.done}/{row.data.total} ({row.data.pct}%)
                </span>
              </div>
              <div className="h-2 rounded-full bg-[var(--bg-subtle)] overflow-hidden">
                <div className={`h-full ${row.color}`} style={{ width: `${row.data.pct}%` }} />
              </div>
            </div>
          ))}
        </div>

        {/* Intelligent Recommendations */}
        <div className="lab-card p-5 space-y-3 border-l-4 border-l-[var(--accent-cyan)]">
          <div className="text-xs font-semibold uppercase tracking-wider text-[var(--accent-cyan)]">
            Intelligent Next-Step Recommendation
          </div>
          <h2 className="text-lg font-bold">{rec.lesson.title}</h2>
          <p className="text-xs text-[var(--text-secondary)] leading-relaxed">{rec.reason}</p>
          <div className="text-[11px] text-[var(--text-muted)]">
            Module: {rec.lesson.moduleName} · {rec.lesson.estimatedMinutes} min ·{' '}
            <span className="capitalize">{rec.lesson.difficulty}</span>
          </div>
          <button
            type="button"
            onClick={() => navigateTo(rec.lesson.moduleId, rec.lesson.id)}
            className="inline-flex items-center gap-1.5 px-4 py-2 rounded-lg bg-[var(--accent-cyan)] text-slate-950 font-semibold text-xs"
          >
            <span>Open Recommended Lesson</span>
            <ArrowRight className="w-3.5 h-3.5" />
          </button>
        </div>

        {/* Achievements */}
        <div className="lab-card p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-bold">Achievements & Badges</h2>
            <Award className="w-4 h-4 text-amber-400" />
          </div>
          <ul className="space-y-2 list-none p-0 m-0">
            {state.achievements.map((ach) => (
              <li
                key={ach}
                className="flex items-center gap-2 text-xs px-3 py-2 rounded-lg bg-[var(--bg-elevated)] border border-[var(--border-subtle)]"
              >
                <Award className="w-3.5 h-3.5 text-amber-400 shrink-0" />
                <span>{ach}</span>
              </li>
            ))}
          </ul>
          <button
            type="button"
            onClick={() => navigateTo('assessments')}
            className="text-xs text-[var(--accent-cyan)] hover:underline"
          >
            Earn mastery & certificates in Assessments →
          </button>
        </div>
      </div>

      {/* Connected Mini-Roadmap + Concept Mastery */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-5">
        <div className="lab-card p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-bold">Visual Learning Roadmap</h2>
            <button
              type="button"
              onClick={() => navigateTo('roadmap')}
              className="text-xs text-[var(--accent-cyan)] hover:underline"
            >
              Open Full Roadmap →
            </button>
          </div>
          <div className="flex flex-wrap gap-2">
            {ROADMAP_NODES.map((node, i) => {
              const done =
                node.requiredLessonIds.length > 0 &&
                node.requiredLessonIds.every((id) => state.completedLessons.includes(id));
              return (
                <button
                  key={node.id}
                  type="button"
                  onClick={() => navigateTo(node.section)}
                  className={`px-3 py-2 rounded-lg text-xs border text-left transition-colors ${
                    done
                      ? 'border-emerald-500/40 bg-emerald-500/10 text-emerald-300'
                      : 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] hover:border-[var(--accent-blue)]'
                  }`}
                >
                  <span className="font-mono text-[10px] opacity-70 mr-1">{i + 1}.</span>
                  <span className="font-semibold">{node.title}</span>
                </button>
              );
            })}
          </div>
        </div>

        <div className="lab-card p-5 space-y-3">
          <div className="flex items-center justify-between">
            <h2 className="text-base font-bold">Concept Mastery Analytics</h2>
            <button
              type="button"
              onClick={() => navigateTo('assessments')}
              className="text-xs text-[var(--accent-cyan)] hover:underline"
            >
              Practice Weak Topics →
            </button>
          </div>
          <div className="grid grid-cols-1 sm:grid-cols-2 gap-2.5">
            {Object.entries(state.conceptMastery)
              .slice(0, 8)
              .map(([concept, pct]) => (
                <div key={concept} className="space-y-1">
                  <div className="flex justify-between text-[11px]">
                    <span className="truncate font-medium">{concept}</span>
                    <span className="font-mono">{pct}%</span>
                  </div>
                  <div className="h-1.5 rounded-full bg-[var(--bg-subtle)] overflow-hidden">
                    <div
                      className={`h-full ${
                        pct >= 80 ? 'bg-emerald-500' : pct >= 50 ? 'bg-cyan-500' : 'bg-amber-500'
                      }`}
                      style={{ width: `${pct}%` }}
                    />
                  </div>
                </div>
              ))}
          </div>
        </div>
      </div>

      {/* Quick Access to the 5 Core Labs */}
      <section className="space-y-3">
        <h2 className="text-base font-bold">Priority Interactive Laboratories</h2>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-3">
          {[
            { id: 'simulator' as const, title: 'Lab 1 & 2: Live Simulator', desc: 'Real equations + 12-stage particle flow' },
            { id: 'architecture' as const, title: 'Architecture Explorer', desc: '17 clickable LSTM components + 5-step unroll' },
            { id: 'math-lab' as const, title: 'Lab 3: Math Playground', desc: 'Matrix ops, activations & derivations' },
            { id: 'coding-lab' as const, title: 'Lab 4: Python Sandbox', desc: '18 lessons + isolated PyTorch/NumPy runner' },
            { id: 'training' as const, title: 'Training Laboratory', desc: 'Real PyTorch training, loss & residuals' },
          ].map((lab) => (
            <button
              key={lab.id}
              type="button"
              onClick={() => navigateTo(lab.id)}
              className="lab-card p-4 text-left hover:border-[var(--accent-cyan)] transition-colors flex flex-col justify-between gap-2"
            >
              <div>
                <div className="text-xs font-bold text-[var(--accent-cyan)]">{lab.title}</div>
                <div className="text-[11px] text-[var(--text-secondary)] mt-1">{lab.desc}</div>
              </div>
              <div className="text-[11px] font-semibold flex items-center gap-1 text-[var(--accent-blue)]">
                <span>Open Lab</span>
                <ArrowRight className="w-3 h-3" />
              </div>
            </button>
          ))}
        </div>
      </section>
    </div>
  );
};
