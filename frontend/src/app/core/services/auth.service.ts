import { Injectable, signal, computed } from '@angular/core';
import { HttpClient } from '@angular/common/http';
import { Observable, tap } from 'rxjs';
import { AuthResponse, LoginRequest, RegisterRequest, UserProfile } from '../models/api.models';

const TOKEN_KEY = 'langgraph_auth_token';
const USER_KEY = 'langgraph_auth_user';

@Injectable({
  providedIn: 'root'
})
export class AuthService {
  private apiUrl = '/api/auth';

  token = signal<string | null>(this.getStoredToken());
  currentUser = signal<UserProfile | null>(this.getStoredUser());
  isAuthenticated = computed(() => !!this.token());

  constructor(private http: HttpClient) {
    if (this.token()) {
      this.fetchProfile().subscribe({
        error: () => this.logout()
      });
    }
  }

  private getStoredToken(): string | null {
    try {
      return localStorage.getItem(TOKEN_KEY);
    } catch {
      return null;
    }
  }

  private getStoredUser(): UserProfile | null {
    try {
      const data = localStorage.getItem(USER_KEY);
      return data ? JSON.parse(data) : null;
    } catch {
      return null;
    }
  }

  getActiveUserId(): string {
    return this.currentUser()?.user_id || 'default_user';
  }

  register(req: RegisterRequest): Observable<AuthResponse> {
    return this.http.post<AuthResponse>(`${this.apiUrl}/register`, req).pipe(
      tap((res) => this.handleAuthSuccess(res))
    );
  }

  login(req: LoginRequest): Observable<AuthResponse> {
    return this.http.post<AuthResponse>(`${this.apiUrl}/login`, req).pipe(
      tap((res) => this.handleAuthSuccess(res))
    );
  }

  fetchProfile(): Observable<UserProfile> {
    return this.http.get<UserProfile>(`${this.apiUrl}/profile`).pipe(
      tap((profile) => {
        this.currentUser.set(profile);
        localStorage.setItem(USER_KEY, JSON.stringify(profile));
      })
    );
  }

  private handleAuthSuccess(res: AuthResponse): void {
    this.token.set(res.access_token);
    localStorage.setItem(TOKEN_KEY, res.access_token);

    const profile: UserProfile = {
      user_id: res.user_id,
      username: res.username,
      email: res.email,
      created_at: new Date().toISOString()
    };
    this.currentUser.set(profile);
    localStorage.setItem(USER_KEY, JSON.stringify(profile));
  }

  logout(): void {
    this.token.set(null);
    this.currentUser.set(null);
    try {
      localStorage.removeItem(TOKEN_KEY);
      localStorage.removeItem(USER_KEY);
    } catch {}
  }
}
