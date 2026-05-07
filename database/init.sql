-- ============================================================
-- IRIS - Base de données robot multiservices v5
-- ============================================================

CREATE DATABASE IF NOT EXISTS iris_db
  CHARACTER SET utf8mb4
  COLLATE utf8mb4_unicode_ci;

USE iris_db;

-- ============================================================
-- TABLES DE RÉFÉRENCE
-- ============================================================

CREATE TABLE roles (
  id   INT         NOT NULL AUTO_INCREMENT,
  name VARCHAR(50) NOT NULL UNIQUE,
  PRIMARY KEY (id)
);

CREATE TABLE status_robot (
  id    INT         NOT NULL AUTO_INCREMENT,
  label VARCHAR(50) NOT NULL UNIQUE,
  PRIMARY KEY (id)
);

CREATE TABLE severity (
  id    INT         NOT NULL AUTO_INCREMENT,
  label VARCHAR(50) NOT NULL UNIQUE,
  PRIMARY KEY (id)
);

CREATE TABLE type_alert (
  id    INT          NOT NULL AUTO_INCREMENT,
  label VARCHAR(100) NOT NULL UNIQUE,
  PRIMARY KEY (id)
);

CREATE TABLE sensor_type (
  id          INT         NOT NULL AUTO_INCREMENT,
  sensor_type VARCHAR(50) NOT NULL UNIQUE,
  PRIMARY KEY (id)
);

CREATE TABLE type_detections (
  id   INT         NOT NULL AUTO_INCREMENT,
  type VARCHAR(50) NOT NULL UNIQUE,
  PRIMARY KEY (id)
);

-- ============================================================
-- USERS
-- ============================================================

CREATE TABLE users (
  id            INT          NOT NULL AUTO_INCREMENT,
  name          VARCHAR(100) NOT NULL,
  email         VARCHAR(150) NOT NULL UNIQUE,
  password_hash VARCHAR(255) NOT NULL,
  created_at    DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id)
);

CREATE TABLE user_roles (
  user_id INT NOT NULL,
  role_id INT NOT NULL,
  PRIMARY KEY (user_id, role_id),
  CONSTRAINT fk_userroles_user FOREIGN KEY (user_id) REFERENCES users(id),
  CONSTRAINT fk_userroles_role FOREIGN KEY (role_id) REFERENCES roles(id)
);

-- ============================================================
-- ROBOTS
-- ============================================================

CREATE TABLE robots (
  id            INT          NOT NULL AUTO_INCREMENT,
  status_id     INT          NOT NULL,
  name          VARCHAR(100) NOT NULL,
  battery_level INT          NOT NULL DEFAULT 0,
  ip_address    VARCHAR(45)  NULL,
  last_seen     DATETIME     NULL,
  PRIMARY KEY (id),
  CONSTRAINT fk_robots_status FOREIGN KEY (status_id) REFERENCES status_robot(id)
);

-- ============================================================
-- ROOMS
-- ============================================================

CREATE TABLE rooms (
  id          INT          NOT NULL AUTO_INCREMENT,
  code        VARCHAR(20)  NOT NULL UNIQUE,
  floor       INT          NULL,
  description VARCHAR(255) NULL,
  PRIMARY KEY (id)
);

-- ============================================================
-- PROFESSOR_ROOMS (liaison many-to-many)
-- ============================================================

CREATE TABLE professor_rooms (
  user_id INT NOT NULL,
  room_id INT NOT NULL,
  PRIMARY KEY (user_id, room_id),
  CONSTRAINT fk_pr_user FOREIGN KEY (user_id) REFERENCES users(id),
  CONSTRAINT fk_pr_room FOREIGN KEY (room_id) REFERENCES rooms(id)
);

DELIMITER //
CREATE TRIGGER trg_professor_rooms_check
BEFORE INSERT ON professor_rooms
FOR EACH ROW
BEGIN
  DECLARE role_count INT;
  SELECT COUNT(*) INTO role_count
  FROM user_roles ur
  JOIN roles r ON r.id = ur.role_id
  WHERE ur.user_id = NEW.user_id AND r.name = 'professeur';

  IF role_count = 0 THEN
    SIGNAL SQLSTATE '45000'
      SET MESSAGE_TEXT = 'Seul un utilisateur avec le rôle professeur peut être associé à une salle';
  END IF;
END //
DELIMITER ;

-- ============================================================
-- USER_ROBOT (liaison many-to-many)
-- ============================================================

CREATE TABLE user_robot (
  user_id     INT          NOT NULL,
  robot_id    INT          NOT NULL,
  role        VARCHAR(50)  NOT NULL,
  assigned_at DATETIME     NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (user_id, robot_id),
  CONSTRAINT fk_ur_user  FOREIGN KEY (user_id)  REFERENCES users(id),
  CONSTRAINT fk_ur_robot FOREIGN KEY (robot_id) REFERENCES robots(id)
);

-- ============================================================
-- ALERTS
-- ============================================================

CREATE TABLE alerts (
  id           INT      NOT NULL AUTO_INCREMENT,
  robot_id     INT      NOT NULL,
  type_id      INT      NOT NULL,
  severity_id  INT      NOT NULL,
  message      TEXT     NULL,
  is_read      BOOLEAN  NOT NULL DEFAULT FALSE,
  triggered_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  resolved_at  DATETIME NULL,
  PRIMARY KEY (id),
  CONSTRAINT fk_alerts_robot    FOREIGN KEY (robot_id)    REFERENCES robots(id),
  CONSTRAINT fk_alerts_type     FOREIGN KEY (type_id)     REFERENCES type_alert(id),
  CONSTRAINT fk_alerts_severity FOREIGN KEY (severity_id) REFERENCES severity(id)
);

-- ============================================================
-- NAVIGATION_EVENTS (devient la session)
-- ============================================================

CREATE TABLE navigation_events (
  id            INT      NOT NULL AUTO_INCREMENT,
  robot_id      INT      NOT NULL,
  started_time  DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  ended_time    DATETIME NULL,
  start_coord_x FLOAT    NULL,
  start_coord_y FLOAT    NULL,
  end_coord_x   FLOAT    NULL,
  end_coord_y   FLOAT    NULL,
  PRIMARY KEY (id),
  CONSTRAINT fk_nav_robot FOREIGN KEY (robot_id) REFERENCES robots(id)
);

-- ============================================================
-- COMMANDS (liées à navigation_events)
-- ============================================================

CREATE TABLE commands (
  id              INT      NOT NULL AUTO_INCREMENT,
  navigation_id   INT      NOT NULL,
  type            ENUM('vocal', 'tactile') NOT NULL,
  intent_detected VARCHAR(255) NULL,
  created_at      DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id),
  CONSTRAINT fk_commands_navigation FOREIGN KEY (navigation_id) REFERENCES navigation_events(id)
);

-- ============================================================
-- OBSERVATIONS (fusion sensor_data + detections)
-- ============================================================

CREATE TABLE observations (
  id                 INT      NOT NULL AUTO_INCREMENT,
  navigation_id      INT      NOT NULL,
  sensor_type_id     INT      NOT NULL,
  detection_type_id  INT      NULL,
  value              FLOAT    NULL,
  coord_x            FLOAT    NULL,
  coord_y            FLOAT    NULL,
  confidence         FLOAT    NULL,
  metadata           JSON     NULL,
  recorded_at        DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
  PRIMARY KEY (id),

  CONSTRAINT fk_obs_navigation FOREIGN KEY (navigation_id) REFERENCES navigation_events(id),
  CONSTRAINT fk_obs_sensor     FOREIGN KEY (sensor_type_id) REFERENCES sensor_type(id),
  CONSTRAINT fk_obs_detection  FOREIGN KEY (detection_type_id) REFERENCES type_detections(id)
);

-- ============================================================
-- INDEX (performance)
-- ============================================================

CREATE INDEX idx_commands_navigation ON commands(navigation_id);
CREATE INDEX idx_obs_navigation      ON observations(navigation_id);
CREATE INDEX idx_obs_sensor          ON observations(sensor_type_id);
CREATE INDEX idx_obs_detection       ON observations(detection_type_id);
CREATE INDEX idx_userroles_role      ON user_roles(role_id);