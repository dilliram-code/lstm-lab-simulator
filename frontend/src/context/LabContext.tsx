import React, { createContext, useCallback, useContext, useEffect, useState } from 'react';
import { ALL_LESSONS, LESSON_MAP } from '../data/curriculumIndex';
import {
  AnimationSpeed,
  BookmarkItem,
  ExplanationLevel,
  NavSectionId,
  SavedEquation,
  SavedExperimentRun,
  TeachingMode,
  ThemePreference,
  UserNote,
  UserProgressState,
} from '../types/lab';
import {
  BackendHealth,
  fetchBackendHealth,
  loadStateFromBackend,
  syncStateToBackend,
} from '../services/apiClient';

const STORAGE_KEY = 'lstm-virtual-lab-state-v1';
const THEME_KEY = 'lstm-lab-color-scheme';

const DEFAULT_EQUATIONS: SavedEquation[] = [
  {
    id: 'eq-forget',
    title: 'Forget Gate',
    latex: 'f_t = \\sigma(W_f [h_{t-1}; x_t] + b_f)',
    note: 'Decides fraction of previous Cell State C_(t-1) to keep.',
  },
  {
    id: 'eq-cell',
    title: 'Cell State Update',
    latex: 'C_t = f_t \\odot C_{t-1} + i_t \\odot \\tilde{C}_t',
    note: 'Linear-additive memory highway supporting long-term gradient flow.',
  },
  {
    id: 'eq-hidden',
    title: 'Hidden State Output',
    latex: 'h_t = o_t \\odot \\tanh(C_t)',
    note: 'Exposes filtered cell memory as the cell output.',
  },
];

const INITIAL_PROGRESS: UserProgressState = {
  userName: 'Research Learner',
  explanationLevel: 'beginner',
  teachingMode: 'guided',
  currentSection: 'dashboard',
  currentLessonId: 'm1-1',
  completedLessons: [],
  inProgressLessons: ['m1-1'],
  completedChecks: {},
  assessmentScores: {},
  conceptMastery: {
    'AI & ML Foundations': 20,
    'Neurons & Weights': 15,
    'Activation Functions': 15,
    'Backpropagation & Chain Rule': 10,
    'Sequential Data': 10,
    'Recurrent Neural Networks': 5,
    'Vanishing Gradients': 5,
    'LSTM Architecture': 5,
    'Forget Gate': 5,
    'Input Gate': 5,
    'Cell State': 5,
    'Output Gate': 5,
    'LSTM Equations': 5,
    'Forward Propagation': 5,
    'BPTT': 5,
    'Model Evaluation': 5,
    'PyTorch & Keras Implementation': 5,
  },
  completedExperiments: [],
  savedExperimentRuns: [],
  completedProjects: [],
  notes: [
    {
      id: 'note-welcome',
      title: 'Why Cell State Solves Vanishing Gradients',
      section: 'intro-lstm',
      content:
        'Unlike simple RNNs that squash h_t through tanh at every step, C_t updates additively via f_t ⊙ C_(t-1) + i_t ⊙ C_tilde.',
      updatedAt: new Date().toISOString(),
    },
  ],
  bookmarks: [
    {
      id: 'bm-arch',
      label: 'Interactive 17-Component LSTM Cell',
      section: 'architecture',
      createdAt: new Date().toISOString(),
    },
  ],
  savedEquations: DEFAULT_EQUATIONS,
  lessonHistory: [],
  totalLearningSeconds: 0,
  streakDays: 1,
  achievements: ['First Steps in the Lab'],
};

interface LabContextValue {
  state: UserProgressState;
  theme: ThemePreference;
  setTheme: (theme: ThemePreference) => void;
  animationSpeed: AnimationSpeed;
  setAnimationSpeed: (s: AnimationSpeed) => void;
  reduceMotion: boolean;
  setReduceMotion: (b: boolean) => void;
  splitSimulatorOpen: boolean;
  setSplitSimulatorOpen: (b: boolean) => void;
  backendHealth: BackendHealth;
  refreshHealth: () => void;
  navigateTo: (section: NavSectionId, lessonId?: string) => void;
  setExplanationLevel: (level: ExplanationLevel) => void;
  setTeachingMode: (mode: TeachingMode) => void;
  markLessonComplete: (lessonId: string) => void;
  recordKnowledgeCheck: (checkId: string, passed: boolean, concepts: string[]) => void;
  recordAssessmentResult: (
    tier: string,
    score: number,
    total: number,
    conceptDeltas: Record<string, number>
  ) => void;
  saveExperimentRun: (run: SavedExperimentRun) => void;
  markProjectComplete: (projectId: string) => void;
  addNote: (title: string, section: NavSectionId, content: string) => void;
  deleteNote: (id: string) => void;
  toggleBookmark: (label: string, section: NavSectionId, lessonId?: string) => void;
  saveEquation: (title: string, latex: string, note: string) => void;
  updateUserName: (name: string) => void;
  resetProgress: () => void;
}

const LabContext = createContext<LabContextValue | null>(null);

export const LabProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [state, setState] = useState<UserProgressState>(() => {
    try {
      const raw = localStorage.getItem(STORAGE_KEY);
      if (raw) return { ...INITIAL_PROGRESS, ...JSON.parse(raw) };
    } catch {
      // ignore storage errors
    }
    return INITIAL_PROGRESS;
  });

  const [theme, setThemeState] = useState<ThemePreference>(() => {
    try {
      const saved = localStorage.getItem(THEME_KEY);
      if (saved === 'light' || saved === 'dark') return saved;
    } catch {
      // ignore
    }
    return 'dark';
  });

  const [animationSpeed, setAnimationSpeed] = useState<AnimationSpeed>('normal');
  const [reduceMotion, setReduceMotion] = useState<boolean>(() => {
    if (typeof window !== 'undefined' && window.matchMedia) {
      return window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    }
    return false;
  });
  const [splitSimulatorOpen, setSplitSimulatorOpen] = useState(false);
  const [backendHealth, setBackendHealth] = useState<BackendHealth>({ online: false });

  const refreshHealth = useCallback(() => {
    fetchBackendHealth().then(setBackendHealth);
  }, []);

  useEffect(() => {
    refreshHealth();
    loadStateFromBackend('default_learner').then((remote) => {
      if (remote && typeof remote === 'object' && !localStorage.getItem(STORAGE_KEY)) {
        setState((prev) => ({ ...prev, ...(remote as Partial<UserProgressState>) }));
      }
    });
  }, [refreshHealth]);

  // Apply color-scheme meta tag cleanly per Modern Web Guidance
  const setTheme = useCallback((next: ThemePreference) => {
    setThemeState(next);
    const meta = document.querySelector('meta[name="color-scheme"]');
    if (meta) {
      meta.setAttribute('content', next === 'system' ? 'dark light' : next);
    }
    try {
      if (next === 'system') localStorage.removeItem(THEME_KEY);
      else localStorage.setItem(THEME_KEY, next);
    } catch {
      // ignore
    }
  }, []);

  useEffect(() => {
    const meta = document.querySelector('meta[name="color-scheme"]');
    if (meta) {
      meta.setAttribute('content', theme === 'system' ? 'dark light' : theme);
    }
  }, [theme]);

  // Persist locally and sync periodically to FastAPI SQLite
  useEffect(() => {
    try {
      localStorage.setItem(STORAGE_KEY, JSON.stringify(state));
    } catch {
      // ignore
    }
    const timer = window.setTimeout(() => {
      syncStateToBackend('default_learner', state);
    }, 800);
    return () => window.clearTimeout(timer);
  }, [state]);

  // Learning timer (ticks every 15s while visible)
  useEffect(() => {
    const interval = window.setInterval(() => {
      if (!document.hidden) {
        setState((prev) => ({ ...prev, totalLearningSeconds: prev.totalLearningSeconds + 15 }));
      }
    }, 15000);
    return () => window.clearInterval(interval);
  }, []);

  const navigateTo = useCallback((section: NavSectionId, lessonId?: string) => {
    setState((prev) => {
      const targetLesson = lessonId || prev.currentLessonId;
      const lessonObj = LESSON_MAP[targetLesson];
      const nextInProgress =
        lessonId && !prev.completedLessons.includes(lessonId) && !prev.inProgressLessons.includes(lessonId)
          ? [...prev.inProgressLessons, lessonId]
          : prev.inProgressLessons;

      const nextHistory =
        lessonObj && lessonId
          ? [
              { lessonId: lessonObj.id, title: lessonObj.title, visitedAt: new Date().toISOString() },
              ...prev.lessonHistory.filter((h) => h.lessonId !== lessonObj.id),
            ].slice(0, 20)
          : prev.lessonHistory;

      return {
        ...prev,
        currentSection: section,
        currentLessonId: targetLesson,
        inProgressLessons: nextInProgress,
        lessonHistory: nextHistory,
      };
    });
    window.scrollTo({ top: 0, behavior: 'auto' });
  }, []);

  const setExplanationLevel = useCallback((explanationLevel: ExplanationLevel) => {
    setState((prev) => ({ ...prev, explanationLevel }));
  }, []);

  const setTeachingMode = useCallback((teachingMode: TeachingMode) => {
    setState((prev) => ({ ...prev, teachingMode }));
  }, []);

  const markLessonComplete = useCallback((lessonId: string) => {
    setState((prev) => {
      const completedLessons = prev.completedLessons.includes(lessonId)
        ? prev.completedLessons
        : [...prev.completedLessons, lessonId];
      const inProgressLessons = prev.inProgressLessons.filter((id) => id !== lessonId);
      const achievements = [...prev.achievements];
      if (completedLessons.length >= 5 && !achievements.includes('Deep Learning Explorer (5+ Lessons)')) {
        achievements.push('Deep Learning Explorer (5+ Lessons)');
      }
      if (completedLessons.length >= ALL_LESSONS.length && !achievements.includes('Curriculum Graduate')) {
        achievements.push('Curriculum Graduate');
      }
      return { ...prev, completedLessons, inProgressLessons, achievements };
    });
  }, []);

  const recordKnowledgeCheck = useCallback((checkId: string, passed: boolean, concepts: string[]) => {
    setState((prev) => {
      const nextMastery = { ...prev.conceptMastery };
      for (const c of concepts) {
        const cur = nextMastery[c] ?? 10;
        nextMastery[c] = passed ? Math.min(100, cur + 15) : Math.max(5, cur - 5);
      }
      return {
        ...prev,
        completedChecks: { ...prev.completedChecks, [checkId]: passed },
        conceptMastery: nextMastery,
      };
    });
  }, []);

  const recordAssessmentResult = useCallback(
    (tier: string, score: number, total: number, conceptDeltas: Record<string, number>) => {
      setState((prev) => {
        const prevEntry = prev.assessmentScores[tier];
        const nextMastery = { ...prev.conceptMastery };
        for (const [concept, pct] of Object.entries(conceptDeltas)) {
          nextMastery[concept] = Math.round(Math.max(nextMastery[concept] ?? 0, pct));
        }
        const achievements = [...prev.achievements];
        if (score === total && !achievements.includes(`Perfect ${tier.toUpperCase()} Assessment`)) {
          achievements.push(`Perfect ${tier.toUpperCase()} Assessment`);
        }
        return {
          ...prev,
          assessmentScores: {
            ...prev.assessmentScores,
            [tier]: {
              score: Math.max(prevEntry?.score ?? 0, score),
              total,
              attempts: (prevEntry?.attempts ?? 0) + 1,
            },
          },
          conceptMastery: nextMastery,
          achievements,
        };
      });
    },
    []
  );

  const saveExperimentRun = useCallback((run: SavedExperimentRun) => {
    setState((prev) => {
      const completedExperiments = prev.completedExperiments.includes(run.experimentId)
        ? prev.completedExperiments
        : [...prev.completedExperiments, run.experimentId];
      const achievements = [...prev.achievements];
      if (completedExperiments.length >= 3 && !achievements.includes('Experimental Scientist (3+ Experiments)')) {
        achievements.push('Experimental Scientist (3+ Experiments)');
      }
      return {
        ...prev,
        completedExperiments,
        savedExperimentRuns: [run, ...prev.savedExperimentRuns].slice(0, 30),
        achievements,
      };
    });
  }, []);

  const markProjectComplete = useCallback((projectId: string) => {
    setState((prev) => ({
      ...prev,
      completedProjects: prev.completedProjects.includes(projectId)
        ? prev.completedProjects
        : [...prev.completedProjects, projectId],
    }));
  }, []);

  const addNote = useCallback((title: string, section: NavSectionId, content: string) => {
    setState((prev) => ({
      ...prev,
      notes: [
        {
          id: `note-${Date.now()}`,
          title: title.trim() || 'Untitled Lab Note',
          section,
          content,
          updatedAt: new Date().toISOString(),
        },
        ...prev.notes,
      ],
    }));
  }, []);

  const deleteNote = useCallback((id: string) => {
    setState((prev) => ({ ...prev, notes: prev.notes.filter((n) => n.id !== id) }));
  }, []);

  const toggleBookmark = useCallback((label: string, section: NavSectionId, lessonId?: string) => {
    setState((prev) => {
      const exists = prev.bookmarks.some((b) => b.section === section && b.lessonId === lessonId);
      const bookmarks: BookmarkItem[] = exists
        ? prev.bookmarks.filter((b) => !(b.section === section && b.lessonId === lessonId))
        : [
            {
              id: `bm-${Date.now()}`,
              label,
              section,
              lessonId,
              createdAt: new Date().toISOString(),
            },
            ...prev.bookmarks,
          ];
      return { ...prev, bookmarks };
    });
  }, []);

  const saveEquation = useCallback((title: string, latex: string, note: string) => {
    setState((prev) => ({
      ...prev,
      savedEquations: [
        { id: `eq-${Date.now()}`, title, latex, note },
        ...prev.savedEquations.filter((e) => e.latex !== latex),
      ],
    }));
  }, []);

  const updateUserName = useCallback((userName: string) => {
    setState((prev) => ({ ...prev, userName: userName.trim() || 'Research Learner' }));
  }, []);

  const resetProgress = useCallback(() => {
    setState(INITIAL_PROGRESS);
    try {
      localStorage.removeItem(STORAGE_KEY);
    } catch {
      // ignore
    }
  }, []);

  return (
    <LabContext.Provider
      value={{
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
        refreshHealth,
        navigateTo,
        setExplanationLevel,
        setTeachingMode,
        markLessonComplete,
        recordKnowledgeCheck,
        recordAssessmentResult,
        saveExperimentRun,
        markProjectComplete,
        addNote,
        deleteNote,
        toggleBookmark,
        saveEquation,
        updateUserName,
        resetProgress,
      }}
    >
      <div className={reduceMotion ? 'reduce-motion-active' : ''}>{children}</div>
    </LabContext.Provider>
  );
};

export function useLab(): LabContextValue {
  const ctx = useContext(LabContext);
  if (!ctx) throw new Error('useLab must be used within LabProvider');
  return ctx;
}
