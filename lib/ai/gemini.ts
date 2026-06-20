import { genkit } from 'genkit';
import { googleAI } from '@genkit-ai/google-genai';
import { z } from 'genkit';
import { 
  PROMPT_REPORT_ANALYSIS, 
  PROMPT_SOAP_NOTE, 
  PROMPT_DIAGNOSIS_ASSIST, 
  PROMPT_DISCHARGE_SUMMARY, 
  PROMPT_ALERT_TRIAGE, 
  PROMPT_VISIT_GUIDE, 
  PROMPT_OPERATIONAL_INSIGHT 
} from './prompts';
import { Alert } from '../../types';

let _aiInstance = null;
function getAi() {
  if (_aiInstance) return _aiInstance;
  const apiKey = process.env.GEMINI_API_KEY;
  if (!apiKey) {
    console.warn('GEMINI_API_KEY not set; Genkit will not be initialized.');
    return null;
  }
  _aiInstance = genkit({ plugins: [googleAI({ apiKey })] });
  return _aiInstance;
}

// Helper to query Gemini via Genkit
async function queryGemini(systemPrompt, userContent, schema = null) {
  const ai = getAi();
  if (!ai) throw new Error('Genkit AI not initialized.');

  const response = await ai.generate({
    model: 'googleai/gemini-1.5-flash',
    prompt: `${systemPrompt}\n\nUser Input Data:\n${userContent}`,
    config: {}
  });

  if (!response.text || response.text.trim() === '') {
    throw new Error('Empty text output from Gemini model');
  }
  // Return raw text; callers will parse if needed
  return response.text.trim();
}

// Zod schema for report analysis output (matches mockReportAnalysis)
const ReportAnalysisSchema = z.object({
  summary: z.string(),
  criticalFlags: z.array(z.object({
    field: z.string(),
    value: z.string(),
    range: z.string(),
    severity: z.enum(['critical', 'high', 'medium', 'low']),
    explanation: z.string()
  })),
  suggestedFollowUp: z.array(z.string()),
  confidenceScore: z.number()
});

export const getReportAnalysis = async (reportText: string, patientContext?: string) => {
  try {
    const input = `Patient Context: ${patientContext || 'Unknown'}\nExtracted Lab Report Text: ${reportText}`;
    const result = await queryGemini(PROMPT_REPORT_ANALYSIS.system, input, ReportAnalysisSchema);
    return result;
  } catch (err) {
    console.error('Report analysis error, returning default:', err);
    return {
      summary: '',
      criticalFlags: [],
      suggestedFollowUp: [],
      confidenceScore: 0
    } as any;
  }
};

export const getSoapNote = async (dictationText: string) => {
  try {
    const result = await queryGemini(PROMPT_SOAP_NOTE.system, dictationText);
    return result;
  } catch (err) {
    console.error('SOAP note error, returning empty string:', err);
    return '';
  }
};

const DiagnosisAssistSchema = z.object({
  differentials: z.array(z.object({
    icdCode: z.string(),
    condition: z.string(),
    confidence: z.number(),
    rationale: z.string()
  }))
});
export const getDiagnosisAssist = async (symptoms: string, history?: string, currentMeds?: string) => {
  try {
    const input = `Symptoms: ${symptoms}\nHistory: ${history || 'N/A'}\nCurrent Medications: ${currentMeds || 'N/A'}`;
    const result = await queryGemini(PROMPT_DIAGNOSIS_ASSIST.system, input, DiagnosisAssistSchema);
    return result;
  } catch (err) {
    console.error('Diagnosis assist error, returning empty array:', err);
    return { differentials: [] } as any;
  }
};

export const getDischargeSummary = async (patientData: any) => {
  try {
    const input = JSON.stringify(patientData, null, 2);
    const result = await queryGemini(PROMPT_DISCHARGE_SUMMARY.system, input);
    return result;
  } catch (err) {
    console.error('Discharge summary error, returning empty string:', err);
    return '';
  }
};

const AlertTriageSchema = z.array(z.object({
  id: z.string(),
  priority: z.enum(['critical', 'high', 'medium', 'low']),
  aiRationale: z.string()
}));
export const getAlertTriage = async (alerts: Alert[], patientContexts?: string) => {
  try {
    const input = `Alerts Queue:\n${JSON.stringify(alerts, null, 2)}\n\nPatient Contexts:\n${patientContexts || 'N/A'}`;
    const result = await queryGemini(PROMPT_ALERT_TRIAGE.system, input, AlertTriageSchema);
    return result;
  } catch (err) {
    console.error('Alert triage error, returning empty array:', err);
    return [] as any;
  }
};

export const getVisitGuide = async (type: string, diagnosisCodes?: string) => {
  try {
    const input = `Appointment Type: ${type}\nDiagnosis Codes: ${diagnosisCodes || 'N/A'}`;
    const result = await queryGemini(PROMPT_VISIT_GUIDE.system, input);
    return result;
  } catch (err) {
    console.error('Visit guide error, returning empty string:', err);
    return '';
  }
};

const OperationalInsightSchema = z.object({
  insights: z.array(z.string()),
  actions: z.array(z.string())
});
export const getOperationalInsight = async (stats: any) => {
  try {
    const input = JSON.stringify(stats, null, 2);
    const result = await queryGemini(PROMPT_OPERATIONAL_INSIGHT.system, input, OperationalInsightSchema);
    return result;
  } catch (err) {
    console.error('Operational insight error, returning empty object:', err);
    return { insights: [], actions: [] } as any;
  }
};
