import React from 'react';
import { ArrowRight, CheckCircle2, Circle, Clock, Lock, ShieldAlert } from 'lucide-react';
import { useLab } from '../../context/LabContext';
import { ROADMAP_NODES } from '../../data/navItems';

type NodeStatus = 'completed' | 'in-progress' | 'assessment-required' | 'available' | 'not-started';

export const RoadmapView: React.FC = () => {
  const { state, navigateTo } = useLab();

  const computeStatus = (idx: number): NodeStatus => {
    const node = ROADMAP_NODES[idx];
    const lessonsDone =
      node.requiredLessonIds.length === 0 ||
      node.requiredLessonIds.every((id) => state.completedLessons.includes(id));

    const avgMastery =
      node.requiredConcepts.length === 0
        ? 100
        : node.requiredConcepts.reduce((sum, c) => sum + (state.conceptMastery[c] ?? 0), 0) /
          node.requiredConcepts.length;

    const prereqsMet = node.prerequisiteIds.every((pid) => {
      const pIdx = ROADMAP_NODES.findIndex((n) => n.id === pid);
      if (pIdx < 0) return true;
      const pNode = ROADMAP_NODES[pIdx];
      return pNode.requiredLessonIds.every((lid) => state.completedLessons.includes(lid));
    });

    if (lessonsDone && avgMastery >= 70) return 'completed';
    if (lessonsDone && avgMastery < 70 && node.requiredLessonIds.length > 0) return 'assessment-required';
    if (
      node.requiredLessonIds.some(
        (id) => state.completedLessons.includes(id) || state.inProgressLessons.includes(id)
      )
    ) {
      return 'in-progress';
    }
    if (prereqsMet || idx === 0) return 'available';
    return 'not-started';
  };

  const statusMeta: Record<
    NodeStatus,
    { label: string; badgeClass: string; icon: React.ReactNode }
  > = {
    completed: {
      label: 'Completed',
      badgeClass: 'border-emerald-500/50 bg-emerald-500/15 text-emerald-300',
      icon: <CheckCircle2 className="w-4 h-4 text-emerald-400" />,
    },
    'in-progress': {
      label: 'In Progress',
      badgeClass: 'border-blue-500/50 bg-blue-500/15 text-blue-300',
      icon: <Clock className="w-4 h-4 text-blue-400" />,
    },
    'assessment-required': {
      label: 'Assessment Required',
      badgeClass: 'border-amber-500/50 bg-amber-500/15 text-amber-300',
      icon: <ShieldAlert className="w-4 h-4 text-amber-400" />,
    },
    available: {
      label: 'Available',
      badgeClass: 'border-cyan-500/50 bg-cyan-500/15 text-cyan-300',
      icon: <Circle className="w-4 h-4 text-cyan-400" />,
    },
    'not-started': {
      label: 'Not Started (Prereqs Recommended)',
      badgeClass: 'border-[var(--border-subtle)] bg-[var(--bg-elevated)] text-[var(--text-muted)]',
      icon: <Lock className="w-4 h-4 text-[var(--text-muted)]" />,
    },
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold">Master Learning Roadmap</h1>
          <p className="text-sm text-[var(--text-secondary)]">
            Connected 13-stage progression from AI Foundations to Real-World LSTM Mastery. Every node is clickable;
            prerequisites guard against skipping core concepts unintentionally.
          </p>
        </div>
        <div className="flex flex-wrap gap-2 text-[11px]">
          {Object.entries(statusMeta).map(([key, meta]) => (
            <span key={key} className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-full border ${meta.badgeClass}`}>
              {meta.icon}
              <span>{meta.label}</span>
            </span>
          ))}
        </div>
      </div>

      {/* Connected Flow Graph */}
      <div className="relative space-y-3">
        {ROADMAP_NODES.map((node, idx) => {
          const st = computeStatus(idx);
          const meta = statusMeta[st];
          const avgMastery = Math.round(
            node.requiredConcepts.reduce((sum, c) => sum + (state.conceptMastery[c] ?? 0), 0) /
              Math.max(1, node.requiredConcepts.length)
          );

          return (
            <div key={node.id} className="relative">
              <div className={`lab-card p-4 sm:p-5 border transition-colors ${meta.badgeClass}`}>
                <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
                  <div className="flex items-start gap-3">
                    <div className="w-8 h-8 rounded-full bg-[var(--bg-canvas)] border border-[var(--border-strong)] flex items-center justify-center font-mono text-xs font-bold shrink-0">
                      {idx + 1}
                    </div>
                    <div>
                      <div className="flex flex-wrap items-center gap-2">
                        <h2 className="text-base font-bold text-[var(--text-primary)]">{node.title}</h2>
                        <span className="inline-flex items-center gap-1 text-[11px] font-semibold px-2 py-0.5 rounded-full bg-[var(--bg-canvas)]">
                          {meta.icon}
                          {meta.label}
                        </span>
                      </div>
                      <p className="text-xs text-[var(--text-secondary)] mt-1">{node.subtitle}</p>
                      <div className="text-[11px] text-[var(--text-muted)] mt-1">
                        Concept Mastery: <strong className="text-[var(--text-primary)]">{avgMastery}%</strong> · Key concepts:{' '}
                        {node.requiredConcepts.join(', ')}
                      </div>
                    </div>
                  </div>

                  <div className="flex items-center gap-2 shrink-0">
                    {st === 'assessment-required' && (
                      <button
                        type="button"
                        onClick={() => navigateTo('assessments')}
                        className="px-3 py-2 rounded-lg bg-amber-500 text-slate-950 font-semibold text-xs"
                      >
                        Take Mastery Quiz
                      </button>
                    )}
                    <button
                      type="button"
                      onClick={() => navigateTo(node.section, node.requiredLessonIds[0])}
                      className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-lg bg-[var(--accent-blue)] text-white font-semibold text-xs"
                    >
                      <span>{st === 'not-started' ? 'Preview Anyway' : 'Open Stage'}</span>
                      <ArrowRight className="w-3.5 h-3.5" />
                    </button>
                  </div>
                </div>
              </div>

              {idx < ROADMAP_NODES.length - 1 && (
                <div className="flex justify-center py-1" aria-hidden="true">
                  <div className="w-0.5 h-4 bg-[var(--border-strong)]" />
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
};
