import React, { Suspense, lazy } from 'react';
import { LabProvider, useLab } from './context/LabContext';
import { AppShell } from './components/layout/AppShell';
import { DashboardView } from './components/dashboard/DashboardView';
import { CompactSideSimulator } from './components/labs/LiveSimulatorView';

const RoadmapView = lazy(() =>
  import('./components/dashboard/RoadmapView').then((m) => ({ default: m.RoadmapView }))
);
const LessonModuleView = lazy(() =>
  import('./components/curriculum/LessonModuleView').then((m) => ({ default: m.LessonModuleView }))
);
const LSTMArchitectureView = lazy(() =>
  import('./components/labs/LSTMArchitectureView').then((m) => ({ default: m.LSTMArchitectureView }))
);
const GateMasterclassView = lazy(() =>
  import('./components/labs/GateMasterclassView').then((m) => ({ default: m.GateMasterclassView }))
);
const MathPlaygroundView = lazy(() =>
  import('./components/labs/MathPlaygroundView').then((m) => ({ default: m.MathPlaygroundView }))
);
const LiveSimulatorView = lazy(() =>
  import('./components/labs/LiveSimulatorView').then((m) => ({ default: m.LiveSimulatorView }))
);
const ForwardPropagationView = lazy(() =>
  import('./components/labs/ForwardAndBPTTViews').then((m) => ({ default: m.ForwardPropagationView }))
);
const BPTTLabView = lazy(() =>
  import('./components/labs/ForwardAndBPTTViews').then((m) => ({ default: m.BPTTLabView }))
);
const TrainingLabView = lazy(() =>
  import('./components/labs/TrainingLabView').then((m) => ({ default: m.TrainingLabView }))
);
const NNBuilderView = lazy(() =>
  import('./components/labs/NNBuilderView').then((m) => ({ default: m.NNBuilderView }))
);
const CodingLabView = lazy(() =>
  import('./components/labs/CodingLabView').then((m) => ({ default: m.CodingLabView }))
);
const ApplicationsView = lazy(() =>
  import('./components/labs/ApplicationsView').then((m) => ({ default: m.ApplicationsView }))
);
const AdvancedAndCompareView = lazy(() =>
  import('./components/labs/AdvancedAndCompareView').then((m) => ({ default: m.AdvancedAndCompareView }))
);
const ExperimentsView = lazy(() =>
  import('./components/labs/ExperimentsView').then((m) => ({ default: m.ExperimentsView }))
);
const AssessmentsView = lazy(() =>
  import('./components/labs/AssessmentsAndProjectsViews').then((m) => ({ default: m.AssessmentsView }))
);
const ProjectsView = lazy(() =>
  import('./components/labs/AssessmentsAndProjectsViews').then((m) => ({ default: m.ProjectsView }))
);
const GlossaryView = lazy(() =>
  import('./components/labs/GlossaryAndResourcesViews').then((m) => ({ default: m.GlossaryView }))
);
const ResourcesView = lazy(() =>
  import('./components/labs/GlossaryAndResourcesViews').then((m) => ({ default: m.ResourcesView }))
);

const WorkspaceRouter: React.FC = () => {
  const { state } = useLab();

  const renderSection = () => {
    switch (state.currentSection) {
      case 'dashboard':
        return <DashboardView />;
      case 'roadmap':
        return <RoadmapView />;
      case 'foundations':
        return <LessonModuleView moduleId="foundations" />;
      case 'rnn':
        return <LessonModuleView moduleId="rnn" />;
      case 'intro-lstm':
        return <LessonModuleView moduleId="intro-lstm" />;
      case 'architecture':
        return <LSTMArchitectureView />;
      case 'gates':
        return <GateMasterclassView />;
      case 'math-lab':
        return <MathPlaygroundView />;
      case 'simulator':
        return <LiveSimulatorView />;
      case 'forward-prop':
        return <ForwardPropagationView />;
      case 'bptt':
        return <BPTTLabView />;
      case 'training':
        return <TrainingLabView />;
      case 'builder':
        return <NNBuilderView />;
      case 'coding-lab':
        return <CodingLabView />;
      case 'applications':
        return <ApplicationsView />;
      case 'advanced':
        return <AdvancedAndCompareView />;
      case 'experiments':
        return <ExperimentsView />;
      case 'assessments':
        return <AssessmentsView />;
      case 'projects':
        return <ProjectsView />;
      case 'glossary':
        return <GlossaryView />;
      case 'resources':
        return <ResourcesView />;
      default:
        return <DashboardView />;
    }
  };

  return (
    <AppShell splitPanel={<CompactSideSimulator />}>
      <Suspense
        fallback={
          <div className="lab-card p-8 text-center text-sm text-[var(--text-secondary)]">
            Loading laboratory module...
          </div>
        }
      >
        {renderSection()}
      </Suspense>
    </AppShell>
  );
};

export function App() {
  return (
    <LabProvider>
      <WorkspaceRouter />
    </LabProvider>
  );
}

export default App;
