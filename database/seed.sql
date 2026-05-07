-- ============================================================
-- DONNÉES PAR DÉFAUT (v5)
-- ============================================================

-- ROLES
INSERT INTO roles (name) VALUES
  ('admin'),
  ('operateur'),
  ('visiteur'),
  ('professeur'),
  ('etudiant');

-- STATUS ROBOT
INSERT INTO status_robot (label) VALUES
  ('allumé'),
  ('éteint'),
  ('en interaction'),
  ('sans interaction');

-- SEVERITY ALERTES
INSERT INTO severity (label) VALUES
  ('low'),
  ('medium'),
  ('high');

-- TYPES D'ALERTES
INSERT INTO type_alert (label) VALUES
  ('batterie faible'),
  ('obstacle critique'),
  ('connexion perdue'),
  ('erreur capteur'),
  ('surchauffe');

-- TYPES DE CAPTEURS
INSERT INTO sensor_type (sensor_type) VALUES
  ('ultrason'),
  ('imu'),
  ('temperature'),
  ('camera'),
  ('lidar'); -- 🔥 ajouté (très courant pour navigation)

-- TYPES DE DÉTECTIONS
INSERT INTO type_detections (type) VALUES
  ('visage'),
  ('obstacle'),
  ('objet'),
  ('personne'),
  ('mur'),
  ('porte');
