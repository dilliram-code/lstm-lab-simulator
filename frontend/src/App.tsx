import React from 'react';
import { LabProvider, useLab } from './context/LabContext';
import { AppShell } from './components/layout/AppShell';
import { DashboardView } from './components/dashboard/DashboardView';
import { RoadmapView } from './components/dashboard/RoadmapView';
import { LessonModuleView } from './components/curriculum/LessonModuleView';
import { LSTMArchitectureView } from './components/labs/LSTMArchitectureView';
import { GateMasterclassView } from './components/labs/GateMasterclassView';
import { MathPlaygroundView } from './components/labs/MathPlaygroundView';
import { CompactSideSimulator, LiveSimulatorView } from './components/labs/LiveSimulatorView';
import { BPTTLabView, ForwardPropagationView } from './components/labs/ForwardAndBPTTViews';
import { TrainingLabView } from './components/labs/TrainingLabView';
import { NNBuilderView } from './components/labs/NNBuilderView';
import { CodingLabView } from './components/labs/CodingLabView';
import { ApplicationsView } from './components/labs/ApplicationsView';
import { AdvancedAndCompareView } from './components/labs/AdvancedAndCompareView';
import { ExperimentsView } from './components/labs/ExperimentsView';
import { AssessmentsView, ProjectsView } from './components/labs/AssessmentsAndProjectsViews';
import { GlossaryView, ResourcesView } from './components/labs/GlossaryAndResourcesViews';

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

  return <AppShell splitPanel={<CompactSideSimulator />}>{renderSection()}</AppShell>;
};

export function App() {
  return (
    <LabProvider>
      <WorkspaceRouter />
    </LabProvider>
  );
}

export default App;
