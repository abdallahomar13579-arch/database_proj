-- Relational design: features table (3NF-style, one row per patient sample)
CREATE TABLE IF NOT EXISTS patients (
    id SERIAL PRIMARY KEY,
    mean_radius DOUBLE PRECISION, mean_texture DOUBLE PRECISION,
    mean_perimeter DOUBLE PRECISION, mean_area DOUBLE PRECISION,
    mean_smoothness DOUBLE PRECISION, mean_compactness DOUBLE PRECISION,
    mean_concavity DOUBLE PRECISION, mean_concave_points DOUBLE PRECISION,
    mean_symmetry DOUBLE PRECISION, mean_fractal_dimension DOUBLE PRECISION,
    se_radius DOUBLE PRECISION, se_texture DOUBLE PRECISION,
    se_perimeter DOUBLE PRECISION, se_area DOUBLE PRECISION,
    se_smoothness DOUBLE PRECISION, se_compactness DOUBLE PRECISION,
    se_concavity DOUBLE PRECISION, se_concave_points DOUBLE PRECISION,
    se_symmetry DOUBLE PRECISION, se_fractal_dimension DOUBLE PRECISION,
    worst_radius DOUBLE PRECISION, worst_texture DOUBLE PRECISION,
    worst_perimeter DOUBLE PRECISION, worst_area DOUBLE PRECISION,
    worst_smoothness DOUBLE PRECISION, worst_compactness DOUBLE PRECISION,
    worst_concavity DOUBLE PRECISION, worst_concave_points DOUBLE PRECISION,
    worst_symmetry DOUBLE PRECISION, worst_fractal_dimension DOUBLE PRECISION,
    diagnosis SMALLINT NOT NULL CHECK (diagnosis IN (0,1))  -- 1 = malignant
);

-- Same data as JSONB documents (for the data-structure comparison)
CREATE TABLE IF NOT EXISTS patients_json (
    id INT PRIMARY KEY,
    doc JSONB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_patients_json_doc ON patients_json USING GIN (doc);

-- Model run metadata
CREATE TABLE IF NOT EXISTS model_runs (
    run_id SERIAL PRIMARY KEY,
    created_at TIMESTAMPTZ DEFAULT now(),
    algorithm TEXT, accuracy DOUBLE PRECISION, precision_score DOUBLE PRECISION,
    recall DOUBLE PRECISION, f1 DOUBLE PRECISION, roc_auc DOUBLE PRECISION,
    train_rows INT, test_rows INT
);

-- Model outputs written back to the database
CREATE TABLE IF NOT EXISTS predictions (
    id SERIAL PRIMARY KEY,
    patient_id INT REFERENCES patients(id),
    run_id INT REFERENCES model_runs(run_id),
    predicted_label SMALLINT, malignant_probability DOUBLE PRECISION,
    actual_label SMALLINT, risk_class TEXT
);
CREATE INDEX IF NOT EXISTS idx_pred_patient ON predictions(patient_id);
CREATE INDEX IF NOT EXISTS idx_pred_run ON predictions(run_id);
