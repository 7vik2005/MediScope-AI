const API_BASE_URL = process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000/api/v1";

function getHeaders() {
  const token = typeof window !== "undefined" ? localStorage.getItem("mediscope_token") : null;
  const headers: Record<string, string> = {};
  if (token) {
    headers["Authorization"] = `Bearer ${token}`;
  }
  return headers;
}

export async function request(endpoint: string, options: RequestInit = {}) {
  const url = `${API_BASE_URL}${endpoint}`;
  const headers = {
    ...getHeaders(),
    ...options.headers,
  };

  const response = await fetch(url, {
    ...options,
    headers,
  });

  if (!response.ok) {
    const errData = await response.json().catch(() => ({}));
    throw new Error(errData.detail || `Request failed with status ${response.status}`);
  }

  return response.json();
}

// Authentication
export const authApi = {
  login: async (formData: URLSearchParams) => {
    const response = await fetch(`${API_BASE_URL}/auth/login`, {
      method: "POST",
      headers: {
        "Content-Type": "application/x-www-form-urlencoded",
      },
      body: formData.toString(),
    });

    if (!response.ok) {
      const errData = await response.json().catch(() => ({}));
      throw new Error(errData.detail || "Authentication failed");
    }

    return response.json();
  },
  
  register: async (userData: any) => {
    return request("/auth/register", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(userData),
    });
  },

  getMe: async () => {
    return request("/auth/me");
  },
};

// Patients Management
export const patientsApi = {
  list: async () => {
    return request("/patients/");
  },
  
  get: async (id: string) => {
    return request(`/patients/${id}`);
  },
  
  create: async (patientData: any) => {
    return request("/patients/", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patientData),
    });
  },

  update: async (id: string, patientData: any) => {
    return request(`/patients/${id}`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(patientData),
    });
  },

  delete: async (id: string) => {
    return request(`/patients/${id}`, {
      method: "DELETE",
    });
  },
};

// Medical Reports & OCR
export const reportsApi = {
  listForPatient: async (patientId: string) => {
    return request(`/reports/patient/${patientId}`);
  },
  
  getDetails: async (id: string) => {
    return request(`/reports/${id}`);
  },
  
  upload: async (patientId: string, reportType: string, file: File) => {
    const formData = new FormData();
    formData.append("patient_id", patientId);
    formData.append("report_type", reportType);
    formData.append("file", file);

    const headers = getHeaders();
    const url = `${API_BASE_URL}/reports/upload`;
    
    const response = await fetch(url, {
      method: "POST",
      headers,
      body: formData,
    });

    if (!response.ok) {
      const errData = await response.json().catch(() => ({}));
      throw new Error(errData.detail || "File upload failed");
    }

    return response.json();
  },
};

// Predictions & Explainable AI
export const predictionsApi = {
  getForReport: async (reportId: string) => {
    return request(`/predictions/report/${reportId}`);
  },
};

// Clinical Assistant RAG Chat
export const assistantApi = {
  chat: async (patientId: string, message: string) => {
    return request(`/assistant/chat/${patientId}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message }),
    });
  },
  
  getHistory: async (patientId: string) => {
    return request(`/assistant/history/${patientId}`);
  },
};
