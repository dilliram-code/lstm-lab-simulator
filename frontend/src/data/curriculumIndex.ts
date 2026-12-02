import { Lesson } from '../types/lab';
import { MODULE_1_LESSONS } from './curriculumModule1';
import { MODULE_2_LESSONS } from './curriculumModule2';
import { MODULE_3_LESSONS, MODULE_4_LESSONS } from './curriculumModule3And4';

export const ALL_LESSONS: Lesson[] = [
  ...MODULE_1_LESSONS,
  ...MODULE_2_LESSONS,
  ...MODULE_3_LESSONS,
  ...MODULE_4_LESSONS,
];

export const LESSON_MAP: Record<string, Lesson> = Object.fromEntries(
  ALL_LESSONS.map((l) => [l.id, l])
);

export function getLessonsByModule(moduleId: Lesson['moduleId']): Lesson[] {
  return ALL_LESSONS.filter((l) => l.moduleId === moduleId);
}

/**
 * Intelligent recommendation engine (Part 3):
 * Recommends the next lesson based on prerequisites, completed lessons,
 * weak concept mastery, and quiz performance—never recommending advanced
 * content before essential prerequisites are satisfied.
 */
export function getRecommendedLesson(params: {
  completedLessons: string[];
  conceptMastery: Record<string, number>;
  completedChecks: Record<string, boolean>;
}): { lesson: Lesson; reason: string } {
  const { completedLessons, conceptMastery, completedChecks } = params;
  const completedSet = new Set(completedLessons);

  // 1. Check for weak concepts on already-visited lessons where knowledge check wasn't passed
  for (const lesson of ALL_LESSONS) {
    if (completedSet.has(lesson.id)) {
      const checkFailed = lesson.knowledgeChecks.some((kc) => completedChecks[kc.id] === false);
      const lowMastery = lesson.conceptTags.some((tag) => (conceptMastery[tag] ?? 100) < 60);
      if (checkFailed || lowMastery) {
        return {
          lesson,
          reason: `Strengthen "${lesson.conceptTags[0]}" — mastery or knowledge check needs reinforcement.`,
        };
      }
    }
  }

  // 2. Otherwise find the first uncompleted lesson in prerequisite order
  for (const lesson of ALL_LESSONS) {
    if (!completedSet.has(lesson.id)) {
      return {
        lesson,
        reason:
          completedLessons.length === 0
            ? 'Start here: foundational entry point for absolute beginners.'
            : `Next sequential lesson after completing ${completedLessons.length} of ${ALL_LESSONS.length} lessons.`,
      };
    }
  }

  return {
    lesson: ALL_LESSONS[ALL_LESSONS.length - 1],
    reason: 'All core lessons completed! Review or jump into the Capstone Projects & Assessments.',
  };
}
