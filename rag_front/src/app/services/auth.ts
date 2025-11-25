import { Injectable } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable, throwError, of } from 'rxjs';
import { jwtDecode } from 'jwt-decode';
import { catchError, map, switchMap } from 'rxjs/operators';

interface SignupPayload {
  username: string;
  email: string;
  password: string;
}

@Injectable({
  providedIn: 'root'
})
export class AuthService {
  private apiUrl = 'http://127.0.0.1:8000/api/users';

  constructor(private http: HttpClient) {}

  // --- LOGIN ---
  login(username: string, password: string): Observable<any> {
    return this.http.post<any>(`${this.apiUrl}/login/`, { username, password }).pipe(
      map((tokens) => {
        if (tokens.access && tokens.refresh) {
          localStorage.setItem('access', tokens.access);
          localStorage.setItem('refresh', tokens.refresh);
        }
        return tokens;
      })
    );
  }

  // --- SIGNUP ---
  signup(payload: SignupPayload): Observable<any> {
    return this.http.post<any>(`${this.apiUrl}/signup/`, payload);
  }

  // --- LOGOUT ---
  logout(): void {
    localStorage.removeItem('access');
    localStorage.removeItem('refresh');
  }

  // --- TOKENS ---
  getAccessToken(): string | null {
    return localStorage.getItem('access');
  }

  getRefreshToken(): string | null {
    return localStorage.getItem('refresh');
  }

  // --- CHECK EXPIRATION ---
  isTokenExpired(token: string): boolean {
    try {
      const decodedToken: { exp: number } = jwtDecode(token);
      return decodedToken.exp < Date.now() / 1000;
    } catch (error) {
      return true;
    }
  }

  // --- REFRESH TOKEN ---
  refreshAccessToken(): Observable<string | null> {
    const refresh = this.getRefreshToken();
    if (!refresh) {
      return of(null);
    }

    return this.http.post<any>(`${this.apiUrl}/refresh/`, { refresh }).pipe(
      map((res) => {
        if (res.access) {
          localStorage.setItem('access', res.access);
          return res.access;
        }
        return null;
      }),
      catchError(() => of(null))
    );
  }

  // --- CONNECTED USER ---
  isLoggedIn(): boolean {
    const token = this.getAccessToken();
    return !!token && !this.isTokenExpired(token);
  }
}
