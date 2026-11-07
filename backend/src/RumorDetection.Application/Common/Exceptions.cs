namespace RumorDetection.Application.Common;

/// <summary>Сутність не знайдено (404) / Entity not found (404)</summary>
public class NotFoundException(string message) : Exception(message);

/// <summary>Некоректні вхідні дані (400) / Invalid input (400)</summary>
public class ValidationException(string message) : Exception(message);

/// <summary>ML-сервіс недоступний (503) / ML service unavailable (503)</summary>
public class MlServiceUnavailableException(string message, Exception? inner = null) : Exception(message, inner);

