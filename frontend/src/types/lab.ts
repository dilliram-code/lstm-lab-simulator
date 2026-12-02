export type ExplanationLevel = 'beginner' | 'intermediate' | 'advanced';
export type TeachingMode = 'guided' | 'visual' | 'mathematical' | 'practical';
export type ThemePreference = 'system' | 'dark' | 'light';
export type AnimationSpeed = 'slow' | 'normal' | 'fast';

export type NavSectionId =
  | 'dashboard'
  | 'roadmap'
  | 'foundations'
  | 'rnn'
  | 'intro-lstm'
  | 'architecture'
  | 'gates'
  | 'math-lab'
  | 'simulator'
  | 'forward-prop'
  | 'bptt'
  | 'training'
  | 'builder'
  | 'coding-lab'
  | 'applications'
  | 'advanced'
  | 'experiments'
  | 'assessments'
  | 'projects'
  | 'glossary'
  | 'resources';

export interface NavItem {
  id: NavSectionId;
  order: number;
  label: string;
  group: 'Core' | 'Curriculum' | 'Laboratories' | 'Applied & Mastery' | 'Reference';
  description: string;
}

export interface KnowledgeCheck {
  id: string;
  question: string;
  options: string[];
  correctIndex: number;
  explanation: string;
}

export interface Lesson {
  id: string;
  moduleId: 'foundations' | 'rnn' | 'intro-lstm' | 'architecture';
  moduleName: string;
  lessonNumber: number;
  title: string;
  difficulty: ExplanationLevel;
  estimatedMinutes: number;
  prerequisites: string[];
  learningObjectives: string[];
  conceptIntroduction: string;
  beginnerExplanation: string;
  technicalExplanation: string;
  mathematicalExplanation: string;
  mathFormulaLatex?: string;
  visualDemonstrationNote: string;
  recommendedLab: {
    section: NavSectionId;
    label: string;
  };
  workedExample: {
    title: string;
    setup: string;
    steps: string[];
    result: string;
  };
  realWorldConnection: string;
  commonMisconceptions: string[];
  keyTakeaways: string[];
  knowledgeChecks: KnowledgeCheck[];
  practiceExercise: {
    prompt: string;
    hint: string;
    solution: string;
  };
  summary: string;
  nextLessonId: string | null;
  conceptTags: string[];
}

export interface GlossaryEntry {
  id: string;
  term: string;
  category: 'Core Architecture' | 'Gates & States' | 'Mathematics' | 'Training & Optimization' | 'Sequence Models';
  definition: string;
  beginnerExplanation: string;
  technicalExplanation: string;
  formulaLatex: string;
  example: string;
  relatedConcepts: string[];
  relevantLessons: Array<{ id: string; title: string; section: NavSectionId }>;
}

export type QuestionType =
  | 'multiple-choice'
  | 'true-false'
  | 'fill-blank'
  | 'match'
  | 'formula-id'
  | 'numerical'
  | 'diagram-label'
  | 'debugging'
  | 'scenario'
  | 'code-completion'
  | 'practical';

export interface AssessmentQuestion {
  id: string;
  type: QuestionType;
  difficulty: ExplanationLevel;
  concept: string;
  prompt: string;
  codeSnippet?: string;
  options?: string[];
  correctAnswer: string;
  matchPairs?: Array<{ left: string; right: string }>;
  numericTolerance?: number;
  explanation: string;
  hint: string;
}

export interface ExperimentRecord {
  id: string;
  experimentNumber: number;
  title: string;
  researchQuestion: string;
  hypothesis: string;
  variables: {
    independent: string;
    dependent: string;
    controlled: string;
  };
  setupDescription: string;
  procedure: string[];
  defaultParams: {
    forgetBias: number;
    inputBias: number;
    outputBias: number;
    seqLength: number;
    hiddenUnits: number;
    learningRate: number;
    architecture: 'lstm' | 'rnn' | 'gru' | 'stacked_lstm';
  };
  interpretationGuide: string;
  conclusionTemplate: string;
}

export interface SavedExperimentRun {
  id: string;
  experimentId: string;
  title: string;
  timestamp: string;
  params: Record<string, string | number>;
  summaryMetric: string;
  notes: string;
}

export interface UserNote {
  id: string;
  title: string;
  section: NavSectionId;
  content: string;
  updatedAt: string;
}

export interface BookmarkItem {
  id: string;
  label: string;
  section: NavSectionId;
  lessonId?: string;
  createdAt: string;
}

export interface SavedEquation {
  id: string;
  title: string;
  latex: string;
  note: string;
}

export interface UserProgressState {
  userName: string;
  explanationLevel: ExplanationLevel;
  teachingMode: TeachingMode;
  currentSection: NavSectionId;
  currentLessonId: string;
  completedLessons: string[];
  inProgressLessons: string[];
  completedChecks: Record<string, boolean>; // questionId -> passed
  assessmentScores: Record<string, { score: number; total: number; attempts: number }>;
  conceptMastery: Record<string, number>; // concept -> 0..100
  completedExperiments: string[];
  savedExperimentRuns: SavedExperimentRun[];
  completedProjects: string[];
  notes: UserNote[];
  bookmarks: BookmarkItem[];
  savedEquations: SavedEquation[];
  lessonHistory: Array<{ lessonId: string; title: string; visitedAt: string }>;
  totalLearningSeconds: number;
  streakDays: number;
  achievements: string[];
}
